// One Transformer block. Candidate tokens use sensor signs and observed matches.
const fields = [['link',2],['embedding',256],['embedBias',32],['qkv',3072],['qkvBias',96],['output',1024],['outputBias',32],['up',2048],['upBias',64],['down',2048],['downBias',32],['normA',32],['shiftA',32],['normB',32],['shiftB',32],['read',64],['readBias',2],['probe',128],['probeBias',4]];
const loaded = new Map();
function loadModel(key) {
  if (!loaded.has(key)) {
    const bytes = Uint8Array.from(atob(weights[key]), c=>c.charCodeAt(0));
    const array = new Float32Array(bytes.buffer);
    let offset=0;
    const params={};
    for(const [name,size] of fields){
      params[name]=array.subarray(offset,offset+size);
      offset+=size;
    }
    if(offset!==array.length)throw new Error('Parameter mismatch');
    loaded.set(key,params);
  }
  return loaded.get(key);
}
const indices=[0,1,2,3];
function linear(x,w,b){
  const y=Array.from(b);
  for(let i=0;i<y.length;i++){
    for(let j=0;j<x.length;j++)y[i]+=w[i*x.length+j]*x[j];
  }
  return y;
}
function addNorm(x,skip,w,b){
  const v=x.map((a,i)=>a+skip[i]);
  const mu=v.reduce((a,c)=>a+c,0)/v.length;
  const std=Math.sqrt(1e-5+v.reduce((a,c)=>a+(c-mu)**2,0)/v.length);
  return v.map((a,i)=>(a-mu)/std*w[i]+b[i]);
}
function gelu(x){
  const z=Math.abs(x)/Math.SQRT2;
  const t=1/(1+.3275911*z);
  const erf=1-(((((1.061405429*t-1.453152027)*t+1.421413741)*t-.284496736)*t+.254829592)*t)*Math.exp(-z*z);
  return .5*x*(1+Math.sign(x)*erf);
}
function softmax(v){
  const max=Math.max(...v), u=v.map(x=>Math.exp(x-max)),sum=u.reduce((a,b)=>a+b,0);
  return u.map(x=>x/sum);
}
function infer(key, layout, history){
  const w=loadModel(key);
  const emb=indices.map(i=>{
    const signs=layout.map(m=>(m & (1<<i))?1:-1);
    return linear(signs.concat(signs.map((s,j)=>s*history[j])),w.embedding,w.embedBias);
  });
  const qkv=emb.map(x=>linear(x,w.qkv,w.qkvBias));
  const tokens=qkv.map((q,i)=>{
    const att=[];
    for(let h=0;h<32;h+=8){
      const p=softmax(qkv.map(k=>{
        let sum=0;
        for(let j=h;j<h+8;j++)sum+=q[j]*k[32+j];
        return sum/Math.sqrt(8);
      }));
      for(let j=h;j<h+8;j++)att.push(qkv.reduce((a,v,t)=>a+p[t]*v[64+j],0));
    }
    const x=addNorm(linear(att,w.output,w.outputBias),emb[i],w.normA,w.shiftA);
    return addNorm(linear(linear(x,w.up,w.upBias).map(gelu),w.down,w.downBias),x,w.normB,w.shiftB);
  });
  const head=tokens.map(x=>linear(x,w.read,w.readBias));
  const mean=tokens[0].map((_,j)=>tokens.reduce((a,x)=>a+x[j],0)/4);
  const probes=linear(mean,w.probe,w.probeBias).map((x,j)=>history[j]===0?x:-Infinity);
  const sets=Array.from({length:15},(_,k)=>indices.map(i=>((k+1)>>i)&1));
  const lines=softmax(sets.map(bits=>bits.reduce((a,b,i)=>a+b*head[i][0],0)));
  const belief=lines.indexOf(Math.max(...lines))+1;
  const bits=sets[belief-1],width=bits.reduce((a,b)=>a+b,0);
  const moves=softmax(probes.concat(head.map((pair,i)=>pair[1]+w.link[0]*bits[i]-w.link[1]*(width-1))));
  const action=moves.indexOf(Math.max(...moves));
  return {belief,action,beliefProbability:lines[belief-1],actionProbability:moves[action]};
}
const json=(value,status=200)=>Response.json(value,{status,headers:{'Cache-Control':'no-store'}});
export default {
 async fetch(request){
  const path=new URL(request.url).pathname.replace(/\/+$/,'')||'/';
  if(path==='/api/predict'){
    if(request.method!=='POST')return json({error:'Use POST with JSON'},405);
    if(!request.headers.get('content-type')?.startsWith('application/json'))return json({error:'JSON required'},415);
    if(Number(request.headers.get('content-length'))>1024)return json({error:'Input too large'},413);
    let input;
    try{
      const reader=request.body.getReader();
      const bytes=new Uint8Array(1024);
      let n=0;
      while(true){
        const {value,done}=await reader.read();
        if(done)break;
        if(n+value.length>bytes.length)return json({error:'Input too large'},413);
        bytes.set(value,n);n+=value.length;
      }
      input=JSON.parse(new TextDecoder().decode(bytes.subarray(0,n)));
    }catch{return json({error:'Invalid JSON'},400)}
    const {method,seed,layout,history}=input||{};
    if(typeof method!=='string'||!Number.isInteger(seed)||!Object.hasOwn(weights,method+'-'+seed)||
       !Array.isArray(layout)||layout.length!==4||!layout.every(m=>Number.isInteger(m)&&m>=1&&m<=14)||
       !Array.isArray(history)||history.length!==4||!history.every(x=>[-1,0,1].includes(x)))
       return json({error:'Invalid method, seed, four sensor masks or signal history'},400);
    return json(infer(method+'-'+seed,layout,history));
  }
  if(request.method!=='GET'&&request.method!=='HEAD')return new Response(null,{status:405});
  if(path==='/api/health')return json({status:'ready',models:Object.keys(weights).length,parameters:9032});
  const pdf=path==='/report.pdf';
  if(!pdf&&!Object.hasOwn(pages,path))return new Response('Not found',{status:404});
  return new Response(request.method==='HEAD'?null:pdf?Uint8Array.from(atob(report),c=>c.charCodeAt(0)):pages[path],{
    headers:{'content-type':pdf?'application/pdf':'text/html; charset=utf-8','X-Content-Type-Options':'nosniff'}
  });
 }
};

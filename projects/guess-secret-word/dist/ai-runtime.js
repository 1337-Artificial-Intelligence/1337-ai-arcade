(function(root){
// This worker imports only WebLLM. It never imports game data or the scorer.
function workerMain(){
  let engine;
  self.onmessage=async({data:d})=>{
    try{
      if(d.type==='load'){
        const lib=await import(d.library);
        engine=new lib.MLCEngine({initProgressCallback:p=>postMessage({type:'progress',id:d.id,progress:p.progress,text:p.text})});
        await engine.reload(d.model,{context_window_size:4096});
        postMessage({type:'result',id:d.id,value:true});
      }else if(d.type==='guess'){
        await engine.resetChat();
        const reply=await engine.chat.completions.create({messages:d.messages,...d.generation});
        postMessage({type:'result',id:d.id,value:reply.choices[0].message.content});
      }
    }catch(e){postMessage({type:'error',id:d.id,error:String(e.message||e)});}
  };
}
class LocalOpponent {
  constructor({progress=()=>{},model=root.AIPolicy.MODEL}={}){this.progress=progress;this.model=model;this.nextID=0;this.pending=new Map();}
  stop(reason='AI operation cancelled'){
    this.worker?.terminate();this.worker=null;this.ready=false;
    if(this.url)URL.revokeObjectURL(this.url);this.url=null;
    for(const p of this.pending.values()){clearTimeout(p.timer);p.reject(Error(reason));}this.pending.clear();
  }
  async load(){
    this.stop();if(!navigator.gpu)throw Error('WebGPU is unavailable. Use a WebGPU-enabled Chrome or Edge browser on a compatible device.');
    const adapter=await navigator.gpu.requestAdapter();if(!adapter)throw Error('No WebGPU adapter is available. Check browser hardware acceleration.');
    this.url=URL.createObjectURL(new Blob(['('+workerMain.toString()+')()'],{type:'text/javascript'}));
    this.worker=new Worker(this.url);
    this.worker.onmessage=({data:d})=>{const p=this.pending.get(d.id);if(!p)return;if(d.type==='progress'){this.progress(d);return;}clearTimeout(p.timer);this.pending.delete(d.id);d.type==='error'?p.reject(Error(d.error)):p.resolve(d.value);};
    this.worker.onerror=e=>this.stop('AI worker failed: '+(e.message||'Worker startup failed. Try serving this page from localhost or HTTPS.'));
    const start=performance.now();await this.request({type:'load',library:root.AIPolicy.LIBRARY,model:this.model},600000);this.ready=true;return performance.now()-start;
  }
  request(payload,timeout=60000){return new Promise((resolve,reject)=>{if(!this.worker){reject(Error('AI is not loaded'));return;}const id=++this.nextID;const timer=setTimeout(()=>{this.stop('AI stalled. Its response was discarded; retry the AI.');},timeout);this.pending.set(id,{resolve,reject,timer});this.worker.postMessage({...payload,id});});}
  async guess(completed,{attempts=3,onAttempt=()=>{},temperature=0.4}={}){
    const own=completed.map(r=>r.ai.word),rejected=[];
    for(let attempt=1;attempt<=attempts;attempt++){
      const start=performance.now(),requestWorker=this.worker;let raw;
      const messages=root.AIPolicy.messages(completed,rejected),generation={temperature,top_p:0.9,max_tokens:16,seed:42};
      try{raw=await this.request({type:'guess',messages,generation});}
      catch(e){if(this.worker===requestWorker)this.stop('AI inference failed; reload before retrying.');throw e;}
      try{const word=root.AIPolicy.parseWord(raw,own);onAttempt({attempt,raw,messages,generation,word,format:/^[a-z]+$/i.test(raw.trim())?'plain':'quoted',valid:true,ms:performance.now()-start});return word;}
      catch(e){onAttempt({attempt,raw,messages,generation,valid:false,code:e.code,error:e.message,ms:performance.now()-start});rejected.push({raw:String(raw).slice(0,100),reason:e.message,code:e.code,word:e.code==='duplicate'?root.AIPolicy.parseWord(raw):null});}
    }
    throw Error('AI returned invalid or repeated words three times. Retry without losing the human guess.');
  }
}
root.LocalOpponent=LocalOpponent;
})(globalThis);

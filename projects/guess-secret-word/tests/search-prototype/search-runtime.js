(function(root){
function workerMain(){let search;onmessage=({data:d})=>{try{if(d.type==='load'){search=new PublicSearch(d.publicData);postMessage({id:d.id,value:true});}else if(d.type==='guess'){if(!search)throw Error('Search agent is not ready');postMessage({id:d.id,value:search.choose(d.completed).word});}}catch(e){postMessage({id:d.id,error:e.message});}};}
class SearchOpponent {
 constructor({publicData,onRequest=()=>{}}){this.publicData=publicData;this.onRequest=onRequest;this.pending=new Map();this.nextID=0;this.ready=false;}
 stop(reason='Search agent cancelled'){this.worker?.terminate();this.worker=null;this.ready=false;if(this.url)URL.revokeObjectURL(this.url);this.url=null;for(const p of this.pending.values()){clearTimeout(p.timer);p.reject(Error(reason));}this.pending.clear();}
 request(payload){this.onRequest(structuredClone(payload));return new Promise((resolve,reject)=>{if(!this.worker){reject(Error('Search agent is not loaded'));return;}const id=++this.nextID,timer=setTimeout(()=>{this.stop('Search agent stalled; reload and retry.');},15000);this.pending.set(id,{resolve,reject,timer});this.worker.postMessage({...payload,id});});}
 async load(){this.stop();const start=performance.now();this.url=URL.createObjectURL(new Blob(['const PublicSearch='+root.PublicSearch.toString()+';('+workerMain.toString()+')()'],{type:'text/javascript'}));this.worker=new Worker(this.url);this.worker.onmessage=({data:d})=>{const p=this.pending.get(d.id);if(!p)return;clearTimeout(p.timer);this.pending.delete(d.id);d.error?p.reject(Error(d.error)):p.resolve(d.value);};this.worker.onerror=()=>this.stop('Search worker failed; retry to reload it.');await this.request({type:'load',publicData:this.publicData});this.ready=true;return performance.now()-start;}
 async guess(completed){
  // Only completed word/rank pairs. No hidden lock or extra per-match field is serialized.
  const rows=completed.map(r=>Object.fromEntries(['human','ai'].map(p=>[p,r[p]?.word?{word:r[p].word,rank:r[p].rank}:null])));
  const word=await this.request({type:'guess',completed:rows});
  if(!this.publicData.words.includes(word)||rows.some(r=>r.ai?.word===word))throw Error('Search agent returned an invalid or repeated guess');return word;
 }
}
root.SearchOpponent=SearchOpponent;
})(globalThis);

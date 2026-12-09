(function(root){
const {REFERENCE,REFERENCE_VERSION}=root.WordData;
const {cosine,rankGuess}=root.WordRank;
root.createScorer=function({status=()=>{},progress=()=>{}}={}){
const VECTOR_KEY='https://secret-word.local/reference-'+REFERENCE_VERSION+'-minilm2172-q-single.json';
const fingerprint=REFERENCE.join('|')+'|Xenova/all-MiniLM-L6-v2|2.17.2|quantized|mean|normalized|single';
let extractor,vectors=new Map();const metrics={referenceWords:REFERENCE.length};
async function embed(word){if(!vectors.has(word)){const output=await extractor(word,{pooling:'mean',normalize:true});const v=Array.from(output.data);if(v.length!==384||!v.every(Number.isFinite))throw Error('Invalid embedding');vectors.set(word,v);}return vectors.get(word);}
async function prepareReference(){
  const start=performance.now();let cache;
  try {cache=await caches.open('1337-word-vectors-v1');const response=await cache.match(VECTOR_KEY);if(response){const stored=await response.json();if(stored.fingerprint===fingerprint&&REFERENCE.every(w=>Array.isArray(stored.vectors[w])&&stored.vectors[w].length===384&&stored.vectors[w].every(Number.isFinite))){vectors=new Map(REFERENCE.map(w=>[w,stored.vectors[w]]));metrics.vectorCacheHit=true;metrics.referenceSetupMs=performance.now()-start;metrics.generatedReferenceWords=0;return;}}}catch(e){metrics.vectorCacheReadError=String(e);}
  metrics.vectorCacheHit=false;
  // This first reference embedding provides the prior game's single-target baseline.
  const firstStart=performance.now();await embed(REFERENCE[0]);metrics.singleEmbeddingBaselineMs=performance.now()-firstStart;
  const additionalStart=performance.now();let done=1;
  for(const word of REFERENCE.slice(1)){
    await embed(word);done++;status('Preparing word clues · '+done+' of '+REFERENCE.length);progress(done/REFERENCE.length);
    if(done%8===0)await new Promise(resolve=>setTimeout(resolve,0));
  }
  metrics.additionalReferenceEmbeddingMs=performance.now()-additionalStart;metrics.generatedReferenceWords=REFERENCE.length;
  try {if(cache)await cache.put(VECTOR_KEY,new Response(JSON.stringify({fingerprint,vectors:Object.fromEntries(vectors)}),{headers:{'Content-Type':'application/json'}}));}catch(e){metrics.vectorCacheWriteError=String(e);}
  metrics.referenceSetupMs=performance.now()-start;
}

return {metrics,publicReference(){
  if(!REFERENCE.every(w=>vectors.has(w)))throw Error('Public word embeddings are not ready');
  // Explicit whitelist: never export extra cached words, targets or scorer closures.
  return {words:[...REFERENCE],vectors:REFERENCE.map(w=>[...vectors.get(w)]),version:REFERENCE_VERSION};
},async load(){
const {pipeline,env}=await import('https://cdn.jsdelivr.net/npm/@xenova/transformers@2.17.2');
env.allowLocalModels=false;env.useBrowserCache=true;env.backends.onnx.wasm.numThreads=1;
const start=performance.now();extractor=await pipeline('feature-extraction','Xenova/all-MiniLM-L6-v2',{quantized:true,progress_callback:p=>{if(p.status==='progress'&&Number.isFinite(p.progress)){status('Loading scoring resources · '+Math.round(p.progress)+'%');progress(p.progress/100);}}});metrics.modelLoadingMs=performance.now()-start;await prepareReference();},
async forTarget(target){const targetVector=await embed(target);const table=REFERENCE.map(word=>({word,score:cosine(targetVector,vectors.get(word))}));return async word=>{const v=await embed(word);return rankGuess(target,word,cosine(targetVector,v),table);};}};
};
})(globalThis);

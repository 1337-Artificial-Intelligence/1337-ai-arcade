const $=id=>document.getElementById(id);
const TARGETS=['ocean','mountain','coffee','bicycle','honey']; // Benchmark only; never sent to the worker.
const MODELS=['Llama-3.2-1B-Instruct-q4f32_1-MLC','Llama-3.2-3B-Instruct-q4f32_1-MLC'];
let records=[];
function log(stage,data={}){records.push({stage,at:new Date().toISOString(),...data});sessionStorage.setItem('bounded-comparison',JSON.stringify(records));if(stage!=='attempt'){const tr=document.createElement('tr');for(const t of [stage,JSON.stringify(data)]){const td=document.createElement('td');td.textContent=t;tr.append(td);}$('rows').append(tr);}saveLink();}
function saveLink(){const a=$('download');if(a.dataset.url)URL.revokeObjectURL(a.dataset.url);a.href=URL.createObjectURL(new Blob([JSON.stringify(records,null,2)],{type:'application/json'}));a.dataset.url=a.href;a.download='bounded-llama-comparison.json';a.hidden=false;}
async function cacheCount(model){let n=0;for(const name of await caches.keys()){const c=await caches.open(name);n+=(await c.keys()).filter(r=>r.url.includes(model)).length;}return n;}
$('start').onclick=async()=>{
 $('start').disabled=true;records=[];$('rows').replaceChildren();
 log('protocol',{kind:'REAL local Llama, no simulated opponent',targets:TARGETS,maxAccepted:10,maxAttemptsPerTurn:3,noHumanClues:true,generation:{temperature:0.4,top_p:0.9,max_tokens:16,seed:42},context:4096,correction:'explicit assistant/user rejection reason; matching quotes around a single word only',stop:'exact win, 10 accepted guesses, or first exhausted/technical turn; no rescue turns',qualificationGate:'5/5 reach win or ten guesses without failure and >=3/5 exact wins; necessary small-sample screen, not event certification'});
 try{
 const adapter=await navigator.gpu?.requestAdapter();if(!adapter)throw Error('No WebGPU adapter');const info=adapter.info;log('adapter',{vendor:info?.vendor,architecture:info?.architecture,maxBufferSize:adapter.limits.maxBufferSize,maxStorageBufferBindingSize:adapter.limits.maxStorageBufferBindingSize});
 const lib=await import(AIPolicy.LIBRARY);
 const scorer=createScorer({status:t=>$('status').textContent=t});await scorer.load();log('scorer',{metrics:scorer.metrics});
 for(const model of MODELS){
  const record=lib.prebuiltAppConfig.model_list.find(r=>r.model_id===model);log('registry',{model,supported:!!record,record});if(!record){log('model skipped',{model,reason:'Absent from pinned WebLLM 0.2.80 registry'});continue;}
  let phase='first',milestone=-1;const progress=[];
  const o=new LocalOpponent({model,progress:p=>{$('status').textContent=model+' · '+p.text;progress.push({phase,ms:performance.now(),progress:p.progress,text:p.text});const m=Math.floor((p.progress||0)*10);if(m>milestone){milestone=m;log('loading progress',{model,phase,progress:p.progress,text:p.text});}}});
  try{
   const before=await cacheCount(model),start=performance.now();log('load start',{model,cacheEntriesBefore:before});
   try{const ms=await o.load();log('first load',{model,ms,cacheEntriesBefore:before,cacheEntriesAfter:await cacheCount(model),progress:[...progress]});}catch(e){log('load failure',{model,ms:performance.now()-start,error:e.message,progress:[...progress]});continue;}
   phase='cached';milestone=-1;progress.length=0;log('cached load',{model,ms:await o.load(),progress:[...progress]});
   for(const target of TARGETS){
    const score=await scorer.forTarget(target),completed=[];let outcome='limit',failure=null;
    for(let turn=1;turn<=10;turn++){
     const attempts=[],start=performance.now();let word;
     try{word=await o.guess(completed,{onAttempt:a=>{attempts.push(a);log('attempt',{model,target,turn,...a});}});}catch(e){outcome='failure';failure=e.message;log('turn failure',{model,target,turn,error:failure,ms:performance.now()-start,attempts:attempts.length});break;}
     const ms=performance.now()-start;const rank=await score(word);completed.push({ai:{word,rank}});log('accepted',{model,target,turn,word,rank,ms,attempts:attempts.length});if(word===target){outcome='win';break;}
    }
    log('match result',{model,target,outcome,failure,accepted:completed.length,bestRank:completed.length?Math.min(...completed.map(r=>r.ai.rank)):null,completed});
    if(!o.ready){log('model recovery',{model,ms:await o.load()});}
   }
   log('model complete',{model});
  }catch(e){log('model failure',{model,error:e.message});}finally{o.stop();}
 }
 log('comparison complete');$('status').textContent='Complete. Real Llama comparison saved in the results; no simulated guesses.';
 }catch(e){log('comparison failure',{error:e.message});$('status').textContent='Comparison failed: '+e.message;}
 finally{$('start').disabled=false;saveLink();}
};

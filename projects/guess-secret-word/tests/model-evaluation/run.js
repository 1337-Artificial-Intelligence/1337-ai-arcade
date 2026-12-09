const $=id=>document.getElementById(id);let results=[];
function log(stage,word,value,record={}){results.push({stage,word,value,...record});const tr=document.createElement('tr');for(const text of [stage,word,value]){const td=document.createElement('td');td.textContent=text;tr.append(td);}$('rows').append(tr);sessionStorage.setItem('ai-evaluation-results',JSON.stringify(results));}
async function cacheCount(model){let count=0;for(const name of await caches.keys()){const c=await caches.open(name);count+=(await c.keys()).filter(r=>r.url.includes(model)).length;}return count;}
$('start').onclick=async()=>{
 $('start').disabled=true;results=[];$('rows').replaceChildren();const model=$('model').value;
 let loadStage='initial',milestone=-1;const progress=[];
 const opponent=new LocalOpponent({model,progress:p=>{$('status').textContent=p.text;const mark=Math.floor((p.progress||0)*10);if(mark>milestone){milestone=mark;progress.push({loadStage,progress:p.progress,text:p.text});}}});
 const scorer=createScorer({status:t=>$('status').textContent=t});
 try {
 log('configuration',model,'WebLLM 0.2.80 · temp 0.4 · seed 42 · clean context each request');
 if(!navigator.gpu)throw Error('WebGPU API is absent');const adapter=await navigator.gpu.requestAdapter();if(!adapter)throw Error('No WebGPU adapter is available');
 const info=adapter.info;log('WebGPU adapter','available',JSON.stringify(info?{vendor:info.vendor,architecture:info.architecture,device:info.device,description:info.description}:{}));
 await scorer.load();log('scorer','ready',JSON.stringify(scorer.metrics));
 const before=await cacheCount(model);log('cache before','matching URL entries',String(before),{count:before});
 const initialMs=await opponent.load();log('initial load','ms',initialMs.toFixed(1),{initialMs,cacheEntriesBefore:before,progress:[...progress]});
 const after=await cacheCount(model);log('cache after initial','matching URL entries',String(after),{count:after});
 loadStage='cached';milestone=-1;progress.length=0;
 const cachedMs=await opponent.load();log('cached reload','ms',cachedMs.toFixed(1),{cachedMs,progress:[...progress]});
 for(const target of ['ocean','mountain','coffee']){
   const score=await scorer.forTarget(target),completed=[];
   for(let turn=1;turn<=5;turn++){
     const attempts=[],start=performance.now();let word;
     try{word=await opponent.guess(completed,{onAttempt:a=>{attempts.push(a);if(!a.valid)log('rejected '+target,turn+' · '+JSON.stringify(a.raw),a.error+' · '+a.ms.toFixed(1)+' ms',{attempt:a});}});}
     catch(e){log('turn failure '+target,String(turn),e.message,{attempts,ms:performance.now()-start});break;}
     const ms=performance.now()-start,rank=await score(word);
     log(target,turn+' · '+word,'#'+rank+' · '+ms.toFixed(1)+' ms · '+attempts.length+' attempts',{target,turn,chosenWord:word,rank,ms,attempts});
     completed.push({ai:{word,rank}});if(word===target)break;
   }
   if(!opponent.ready){loadStage='recovery';milestone=-1;log('recovery reload','ms',(await opponent.load()).toFixed(1));}
 }
 // Repeat each deterministic condition twice: same words and rules, only ranks swapped.
 for(const [beachRank,keyboardRank] of [[2,181],[181,2],[2,181],[181,2]]){
   const completed=[{human:{word:'beach',rank:beachRank},ai:{word:'keyboard',rank:keyboardRank}}];const start=performance.now();
   try{const word=await opponent.guess(completed,{temperature:0,onAttempt:a=>log('probe attempt',a.raw,JSON.stringify(a))});log('feedback probe','beach #'+beachRank+' / keyboard #'+keyboardRank,word,{ms:performance.now()-start});}
   catch(e){log('feedback probe failure','beach #'+beachRank+' / keyboard #'+keyboardRank,e.message);}
 }
 log('complete',model,'All planned conditions attempted.');$('status').textContent='Complete. REAL model results below; no simulated opponent.';
 }catch(e){log('failure',model,String(e.stack||e));$('status').textContent='Evaluation failed: '+String(e.message||e);}
 finally{opponent.stop();$('start').disabled=false;const a=$('download');a.href=URL.createObjectURL(new Blob([JSON.stringify(results,null,2)],{type:'application/json'}));a.hidden=false;}
};

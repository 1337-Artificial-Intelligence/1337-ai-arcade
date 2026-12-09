const $=id=>document.getElementById(id);let records=[];
function log(stage,data={}){records.push({stage,...data});if(['request','coverage'].includes(stage))return;if(!['request','coverage'].includes(stage)){const tr=document.createElement('tr');for(const t of [stage,JSON.stringify(data)]){const td=document.createElement('td');td.textContent=t;tr.append(td);}$('rows').append(tr);}const a=$('download');if(a.dataset.url)URL.revokeObjectURL(a.dataset.url);a.href=URL.createObjectURL(new Blob([JSON.stringify(records,null,2)],{type:'application/json'}));a.dataset.url=a.href;a.hidden=false;}
function rng(seed){return()=>{seed=(1664525*seed+1013904223)>>>0;return seed/4294967296;};}
$('start').onclick=async()=>{
 $('start').disabled=true;records=[];$('rows').replaceChildren();let agent;
 try{
 const targets=['ocean','mountain','coffee','bicycle','honey','forest','music','umbrella','library','elephant'],openers=[null,'keyboard','sea'],budget=10;
 log('protocol',{targets,openers,budget,randomSeeds:Array.from({length:20},(_,i)=>i+101),qualification:'All 30 search trials and all 296 free-opening coverage trials must win within ten guesses with zero invalid, duplicate or technical failures. Necessary screen, not broad event certification.'});
 const scorer=createScorer({status:t=>$('status').textContent=t});const start=performance.now();await scorer.load();log('scorer load',{ms:performance.now()-start,metrics:scorer.metrics});
 const publicData=scorer.publicReference();log('public data',{words:publicData.words,vectorCount:publicData.vectors.length,dimensions:publicData.vectors[0].length,version:publicData.version});
 const setup=performance.now();agent=new SearchOpponent({publicData,onRequest:r=>log('request',r.type==='load'?{type:'load',keys:Object.keys(r.publicData),words:r.publicData.words,vectorCount:r.publicData.vectors.length,dimensions:r.publicData.vectors[0].length}:{...r})});log('search load',{ms:await agent.load(),totalMs:performance.now()-setup});
 async function trial(target,opener,kind,seed,coverage=false){
  // Private evaluator scope. The score closure never crosses the worker boundary.
  const score=await scorer.forTarget(target),history=[],turns=[],random=rng(seed||101);let failure=null;
  for(let turn=1;turn<=budget;turn++){
   let word;const begin=performance.now();try{word=turn===1&&opener?opener:kind==='search'?await agent.guess(history):publicData.words.filter(w=>!history.some(r=>r.ai.word===w))[Math.floor(random()*(publicData.words.length-history.length))];}catch(e){failure={kind:'technical',message:e.message};break;}
   const ms=performance.now()-begin;if(!publicData.words.includes(word)){failure={kind:'invalid',word};break;}if(history.some(r=>r.ai.word===word)){failure={kind:'duplicate',word};break;}
   // Exactly one official actual-secret score per accepted round, no private probes.
   const rank=await score(word);turns.push({turn,word,rank,decisionMs:ms,controlledOpener:turn===1&&!!opener});history.push({ai:{word,rank}});if(word===target)break;
  }
  const win=turns.at(-1)?.word===target;const row={agent:kind,target,opener,seed:seed||null,win,guesses:turns.length,bestRank:Math.min(...turns.map(t=>t.rank)),failure,officialScoreCalls:turns.length,turns};log(coverage?'coverage':'trial',row);return row;
 }
 for(const target of targets)for(const opener of openers){await trial(target,opener,'search');for(let seed=101;seed<=120;seed++)await trial(target,opener,'random',seed);$('status').textContent='Evaluated '+target+' / '+(opener||'free opening');await new Promise(r=>setTimeout(r,0));}
 for(const target of publicData.words){await trial(target,null,'search',null,true);}
 // Same completed word, two legally different public ranks. No private score needed.
 const observed=target=>records.find(r=>r.stage==='trial'&&r.agent==='search'&&r.target===target&&r.opener==='sea').turns[0];const a=[{ai:{word:'sea',rank:observed('ocean').rank}}],b=[{ai:{word:'sea',rank:observed('coffee').rank}}];
 try{log('feedback probe',{a,b,decisionA:await agent.guess(a),decisionB:await agent.guess(b)});}catch(e){log('feedback probe failure',{error:e.message});}
 log('complete');$('status').textContent='Complete. Actual MiniLM public-search results, no simulated winner.';
 }catch(e){log('failure',{error:e.message});$('status').textContent='Failed: '+e.message;}finally{agent?.stop();$('start').disabled=false;}
};

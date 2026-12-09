const $=id=>document.getElementById(id);let records=[];
function log(stage,data={}){records.push({stage,...data});if(['request','trial'].includes(stage))return;const tr=document.createElement('tr');for(const t of [stage,JSON.stringify(data)]){const td=document.createElement('td');td.textContent=t;tr.append(td);}$('rows').append(tr);}
function random(seed){return()=>{seed=(1664525*seed+1013904223)>>>0;return seed/4294967296;};}
$('start').onclick=async()=>{$('start').disabled=true;records=[];let agent;try{
 const budget=10,targets=[...WordData.WORDS],rnd=random(20261209),openers=[];while(openers.length<20){const w=WordData.REFERENCE[Math.floor(rnd()*296)];if(!openers.includes(w))openers.push(w);}
 log('protocol',{budget,targets,openers,openingSeed:20261209,conditions:['solo','paired-random-human'],humanSeed:2026,definition:'Win by either player ends paired match; simultaneous exacts are draws. AI win and either-player finish are reported separately. Official rounds include opener. All openings reused across all targets, independent of secret.'});
 const scorer=createScorer({status:t=>$('status').textContent=t});await scorer.load();const publicData=scorer.publicReference();
 for(const mode of ['challenge','friendly']){
  agent=new SearchOpponent({publicData,mode,onRequest:r=>log('request',r.type==='load'?{mode,type:r.type,keys:Object.keys(r.publicData),words:r.publicData.words}:{mode,...r})});log('load',{mode,ms:await agent.load()});
  for(const target of targets){
   const score=await scorer.forTarget(target);
   for(const condition of ['solo','paired-random-human'])for(const opener of mode==='friendly'?openers:[null]){
    if(mode==='friendly')agent.opening=opener;
    const humanRng=random(2026),completed=[],turns=[];let outcome='budget',failure=null;
    for(let turn=1;turn<=budget;turn++){
     let word;const start=performance.now();try{word=await agent.guess(completed);}catch(e){failure=e.message;outcome='failure';break;}
     const ms=performance.now()-start,rank=await score(word);let human=null;
     if(condition!=='solo'){const unused=publicData.words.filter(w=>!completed.some(r=>r.human?.word===w));const hw=unused[Math.floor(humanRng()*unused.length)];human={word:hw,rank:await score(hw)};}
     turns.push({turn,ai:{word,rank},human,decisionMs:ms});
     const feedback=g=>g?{word:g.word,...(mode==='friendly'?{range:GameFeedback.range(g.rank)}:{rank:g.rank})}:null;
     completed.push({human:feedback(human),ai:feedback({word,rank})});
     if(word===target||human?.word===target){outcome=word===target?(human?.word===target?'draw':'ai'):'human';break;}
    }
    log('trial',{mode,target,condition,opener,outcome,failure,rounds:turns.length,turns});
   }
   log('target complete',{mode,target});$('status').textContent=mode+' / '+target;await new Promise(r=>setTimeout(r,0));
  }agent.stop();
 }
 log('complete');$('status').textContent='Complete. Real mode-comparison results.';
}catch(e){log('failure',{error:e.message});$('status').textContent=e.message;}finally{agent?.stop();$('start').disabled=false;const a=$('download');a.href=URL.createObjectURL(new Blob([JSON.stringify(records,null,2)],{type:'application/json'}));a.hidden=false;}};

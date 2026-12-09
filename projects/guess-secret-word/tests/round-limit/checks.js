$('run-limit-checks').onclick=async()=>{const records=[];const check=(name,pass)=>{records.push({name,pass:!!pass});if(!pass)throw Error(name);};const wait=async f=>{const end=performance.now()+20000;while(!f()){if(performance.now()>end)throw Error('Timed out');await new Promise(r=>setTimeout(r,10));}};const lock=word=>{$('guess').value=word;$('form').dispatchEvent(new Event('submit',{bubbles:true,cancelable:true}));};$('run-limit-checks').disabled=true;
try{
 const humans=['sea','river','beach','coast','sand','water','wave','fish','ship','boat'],ais=['tree','forest','leaf','grass','flower','garden','soil','root','wood','branch'];
 for(const mode of ['friendly','challenge']){
  $('mode').value=mode;await __limitTest.load();let m=__limitTest.getMatch();
  for(const result of ['human','ai','draw','limit']){
   let fail=false;m.ai=async completed=>{if(fail)throw Error('Controlled AI recovery check');return completed.length===9&&['ai','draw'].includes(result)?' OCEAN ':ais[completed.length];};await m.start('ocean');
   for(let i=0;i<10;i++){
    if(i){if(i===9&&result==='limit')fail=true;$('next-round').click();}
    check(mode+' '+result+' label round '+(i+1),$('round-label').textContent==='Round '+(i+1)+' of 10');
    if(i===9&&result==='limit'){
     lock(' ');check(mode+' empty input consumes no round',m.state.completed.length===9&&m.state.human===null);
     lock(' SEA ');check(mode+' duplicate consumes no round',m.state.completed.length===9&&m.state.human===null);
     lock(humans[i]);await wait(()=>m.state.aiStatus==='error');check(mode+' AI failure holds round ten',m.state.completed.length===9&&m.state.turn===10&&m.state.human===humans[i]&&!m.state.result);fail=false;$('retry-turn').click();
    }else lock(i===9&&['human','draw'].includes(result)?' OCEAN ':humans[i]);
    await wait(()=>['result','finished'].includes(m.state.phase));check(mode+' '+result+' keeps secret round '+(i+1),m.target==='ocean');check(mode+' '+result+' paired completion '+(i+1),m.state.completed.length===i+1&&$('human-history').children.length===i+1&&$('ai-history').children.length===i+1);
    if(i<9)check(mode+' '+result+' no early end '+(i+1),m.state.phase==='result'&&!m.state.result);
   }
   check(mode+' round ten '+result,m.state.result===result&&m.state.phase==='finished');
   check(mode+' '+result+' final display',!$('finish').hidden&&$('answer').textContent==='ocean'&&$('guess').disabled&&$('next-round').hidden&&!$('round-result').hidden);
   if(result==='limit')check(mode+' no-winner copy',$('finish-title').textContent==='Round limit reached — no winner');
   const prior=JSON.stringify(m.state.completed);m.nextTurn();await new Promise(r=>setTimeout(r,30));check(mode+' '+result+' remains visible',JSON.stringify(m.state.completed)===prior&&!$('finish').hidden&&m.state.turn===10);
   records.push({mode,result,title:$('finish-title').textContent,finalPair:m.state.completed.at(-1),rounds:m.state.completed.length});
   $('next-player').click();await wait(()=>m.state.phase==='choosing'&&m.state.aiStatus==='locked');check(mode+' '+result+' new match reset',m.target!=='ocean'&&m.state.completed.length===0&&!m.state.result&&!m.best('human')&&!m.best('ai')&&$('finish').hidden&&$('round-label').textContent==='Round 1 of 10');
  }
 }
 $('check-status').textContent='PASSED '+records.filter(r=>r.pass).length+' checks · all round-ten outcomes in both modes';
}catch(e){records.push({failure:e.message});$('check-status').textContent='FAILED: '+e.message;}finally{const a=$('check-download');a.href=URL.createObjectURL(new Blob([JSON.stringify(records,null,2)],{type:'application/json'}));a.hidden=false;$('run-limit-checks').disabled=false;}
};
function $(id){return document.getElementById(id);}

(function(){
const $=id=>document.getElementById(id),{WORDS}=WordData,{label}=WordRank;
let mode='friendly';
let modelsReady=false,loading=false,loadEpoch=0,match,confirmation=null,opponent,scorer,scorerReady=false;
const metrics={opponentModel:'MiniLM-guided public vocabulary search',searchVersion:1,aiTurns:[],refreshPolicy:'fresh match; no hidden guesses restored'};
const vocabulary=PublicVocabulary.createVocabularyPanel({words:WordData.REFERENCE,search:$('vocabulary-search'),list:$('vocabulary-words'),count:$('vocabulary-count'),status:$('vocabulary-status'),select:word=>{$('guess').value=word;$('message').textContent='Selected '+word+'. Press Lock guess to submit.';if(!$('guess').disabled)$('guess').focus();}});
function diagnostics(){metrics.scoring=scorer?.metrics;$('metrics').textContent=JSON.stringify(metrics,null,2);}
function chooseTarget(){const choices=WORDS.filter(w=>w!==match?.target);return choices[crypto.getRandomValues(new Uint32Array(1))[0]%choices.length];}
function announce(text){$('status').textContent=text;}
// Never restore old single-player or unfinished competitive state.
try{for(let i=sessionStorage.length-1;i>=0;i--){const key=sessionStorage.key(i);if(key.startsWith('1337-round-')||key.startsWith('1337-test-round-'))sessionStorage.removeItem(key);}}catch{}
function render(){
 const s=match?.state||{phase:'idle',completed:[],result:null},active=s.phase==='choosing',ended=['finished','revealed'].includes(s.phase),last=s.completed.at(-1);
 $('round-label').textContent='Round '+(s.turn||1)+' of 10';
 $('round-state').textContent=ended?'Match complete':s.phase==='result'?'Both guesses revealed':s.phase==='scoring'?'Scoring both locked guesses…':active?'Choose independently. Reveal together.':'Preparing the challenge';
 $('guess').disabled=$('submit').disabled=!modelsReady||!active||s.human!==null;
 const canChoose=!loading&&((s.phase==='idle'&&!modelsReady)||(modelsReady&&active&&s.human===null));
 vocabulary.update({humanWords:s.completed.map(r=>r.human.word),canSelect:canChoose,message:loading?'Preparing the match. You can still search the vocabulary.':s.human&&active?'Your guess is locked. Word selection returns next round.':ended?'Start another match to choose a word.':s.phase==='result'?'Start the next round to choose a word.':canChoose?'Choose a word, then press Lock guess to submit.':'Word selection will return when the match is ready.'});
 $('human-state').textContent=ended?'Match complete':s.phase==='result'?'Guess revealed':s.human?'Your guess is locked: '+s.human:active?'Your move. Take your time.':'Waiting to begin';
 $('ai-state').textContent=ended?'Match complete':s.phase==='result'?'Guess revealed':s.aiStatus==='error'?'AI paused — recovery needed':s.aiStatus==='locked'?'AI guess locked — hidden':s.aiStatus==='thinking'?'AI thinking…':'Waiting to begin';
 // No current AI word is written into the DOM, diagnostics, or accessibility labels.
 $('ai-current').textContent='Current guess stays hidden';
 for(const player of ['human','ai']){
   $(player+'-best').previousElementSibling.textContent=mode==='friendly'?'Best range':'Best rank';
   const best=match?.best(player);$(player+'-best').textContent=best?best.word+' · '+GameFeedback.display(best):'No guesses yet';
   $(player+'-empty').hidden=s.completed.length>0;
   $(player+'-history').replaceChildren(...s.completed.map((row,i)=>{const li=document.createElement('li'),turn=document.createElement('span'),word=document.createElement('strong'),rank=document.createElement('span'),text=document.createElement('small');turn.className='turn';turn.textContent=String(i+1);word.textContent=row[player].word;rank.className='rank';rank.textContent=GameFeedback.display(row[player]);text.textContent=GameFeedback.describe(row[player]);rank.append(text);li.append(turn,word,rank);return li;}));
 }
 $('round-result').hidden=s.phase!=='result'&&!(ended&&last);$('next-round').hidden=s.phase!=='result';if(last)$('pair-result').textContent='Human: '+last.human.word+' '+GameFeedback.display(last.human)+' · AI: '+last.ai.word+' '+GameFeedback.display(last.ai)+'. Both can use these clues next round.';
 $('recovery').hidden=!s.error;$('recovery-text').textContent=s.error||'';$('retry-turn').disabled=loading;
 $('reveal').disabled=$('restart').disabled=!modelsReady||s.phase==='idle'||ended;
 $('finish').hidden=!ended;
 $('form').hidden=ended;$('next-player').disabled=loading;
 if(ended){const copy={limit:['Round limit reached — no winner','You both completed ten guesses. The secret is revealed above. Thanks for playing!'],human:['You found it first!','Your intuition earned this one. Thanks for taking on the AI!'],ai:['The AI found this one!','A good challenge—and another word to explore. Ready for a rematch?'],draw:['Great minds, same word!','You both found the exact answer in the same round. That’s a draw.'],revealed:['Mystery solved, together.','The answer was revealed. This match ends without a winner.']};$('finish-title').textContent=copy[s.result][0];$('finish-text').textContent=copy[s.result][1];$('answer').textContent=match.target;}
 if(active)announce(s.aiStatus==='error'?'AI paused. Your guess is safe; retry when ready.':s.human?'Your guess is locked. Waiting for the AI.':s.aiStatus==='locked'?'The AI is ready. Choose your word when you’re ready.':'You can type while the AI chooses its word.');
 if(s.phase==='result')announce('Round '+s.turn+' complete. Both guesses and ranks are now public.');
 if(ended)announce('Match complete. Welcome to the next player.');
 diagnostics();
}
async function startMatch({draft=''}={}){
 if(!modelsReady)return;confirmation=null;$('confirmation').hidden=true;$('message').textContent='';$('guess').value=draft;
 metrics.aiTurns=[];metrics.mode=mode;
 const target=chooseTarget();await match.start(target);if(match.state.phase==='choosing')$('guess').focus();
}
function createController(){match=new WordMatch.Match({feedback:rank=>mode==='friendly'?{range:GameFeedback.range(rank)}:{rank},scorer:target=>scorer.forTarget(target),ai:async completed=>{
 const start=performance.now(),token=match.epoch;let count=0,invalid=0;
 const word=await opponent.guess(completed,{onAttempt:a=>{count++;if(!a.valid)invalid++;}});
 // No words or response text here: a current guess must remain hidden.
 if(token===match.epoch)metrics.aiTurns.push({completedRoundCount:completed.length,latencyMs:performance.now()-start,attempts:count,invalid});return word;
},changed:render});}
async function loadModels(){
 if(loading)return;const draft=match?'':$('guess').value;mode=$('mode').value;$('mode').disabled=true;loading=true;modelsReady=false;const token=++loadEpoch;
 $('start').disabled=true;$('retry-load').hidden=true;$('progress').hidden=false;$('progress').removeAttribute('value');announce('Preparing the local scoring model…');render();
 try{
   if(!scorerReady){scorer=createScorer({status:announce,progress:p=>{$('progress').max=1;$('progress').value=p;}});await scorer.load();scorerReady=true;}
   opponent?.stop();opponent=new SearchOpponent({publicData:scorer.publicReference(),mode});
   metrics.aiLoadingMs=await opponent.load();if(token!==loadEpoch)return;
   modelsReady=true;$('setup').hidden=true;$('progress').hidden=true;$('notice').textContent='';createController();await startMatch({draft});
 }catch(e){if(token!==loadEpoch)return;metrics.loadError=e.message;announce('The local AI couldn’t start. No match has been lost.');$('notice').textContent=e.message+' Retry loading the local model.';$('retry-load').hidden=false;$('progress').hidden=true;diagnostics();}
 finally{if(token===loadEpoch){loading=false;$('start').disabled=false;render();}}
}
$('opponent-name').textContent='MiniLM-guided search agent';
$('form').addEventListener('submit',e=>{e.preventDefault();try{match.lockHuman($('guess').value);$('message').textContent='Locked. Your word cannot change this round.';}catch(error){$('message').textContent=error.message;}});
$('next-round').onclick=()=>{if(match.state.phase!=='result')return;$('guess').value='';$('message').textContent='';match.nextTurn();$('guess').focus();};
$('retry-turn').onclick=async()=>{
 const token=match.epoch;
 try{if(match.state.phase==='setup-error'){await startMatch();return;}
   if(!opponent.ready){loading=true;render();metrics.aiReloadingMs=await opponent.load();}
   if(token===match.epoch)match.retry();
 }catch(e){if(token===match.epoch){match.state.error=e.message;render();}}finally{loading=false;render();}
};
function confirmAction(kind){confirmation=kind;$('confirmation-title').textContent=kind==='reveal'?'Reveal the answer?':'Start a fresh match?';$('confirmation-text').textContent=kind==='reveal'?'This ends the match without a winner. Any unfinished guesses are discarded.':'This discards both players’ progress and hidden guesses. Neither player wins the abandoned match.';$('confirm').textContent=kind==='reveal'?'Reveal and finish':'Restart with a new word';$('confirmation').hidden=false;$('cancel').focus();}
$('reveal').onclick=()=>confirmAction('reveal');$('restart').onclick=()=>confirmAction('restart');
$('cancel').onclick=()=>{confirmation=null;$('confirmation').hidden=true;$('guess').focus();};
$('confirm').onclick=async()=>{
 const kind=confirmation;confirmation=null;$('confirmation').hidden=true;
 if(kind==='reveal'){match.reveal();opponent.stop();$('message').textContent='';render();$('next-player').focus();}
 if(kind==='restart'){match.cancel();opponent.stop();await resetOpponentAndMatch();}
};
async function resetOpponentAndMatch(){
 loading=true;metrics.aiTurns=[];render();announce('Resetting the AI for a fresh match…');
 try{metrics.aiReloadingMs=await opponent.load();loading=false;await startMatch();}
 catch(e){loading=false;modelsReady=false;announce('Could not restart the AI. No winner was awarded.');$('notice').textContent=e.message;$('retry-load').hidden=false;render();}
}
$('next-player').onclick=async()=>{if(loading)return;match.cancel();opponent.stop();await resetOpponentAndMatch();};
$('start').onclick=loadModels;$('retry-load').onclick=loadModels;
window.addEventListener('pagehide',()=>{match?.cancel();opponent?.stop();});render();
})();

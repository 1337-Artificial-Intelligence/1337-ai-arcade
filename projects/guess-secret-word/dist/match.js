(function(root){
const ROUND_LIMIT=10;
const normalize=value=>String(value).trim().toLowerCase();
function validateWord(raw,previous=[]){if(typeof raw!=='string')throw Error('No valid word was returned.');const word=normalize(raw);if(!/^[a-z]{1,48}$/.test(word))throw Error('Enter one English word using 1–48 letters A–Z.');if(previous.includes(word))throw Error('You already used that word. Try a new one.');return word;}
class Match {
  constructor({ai,scorer,changed=()=>{},feedback=rank=>({rank})}){this.feedback=feedback;this.ai=ai;this.scorer=scorer;this.changed=changed;this.epoch=0;this.state={phase:'idle',completed:[],result:null};}
  async start(target){
    const token=++this.epoch;this.target=target;this.score=null;
    this.state={phase:'preparing',completed:[],result:null,human:null,ai:null,aiStatus:'waiting',error:null,turn:1};this.changed();
    try{const score=await this.scorer(target);if(token!==this.epoch)return;this.score=score;this.nextTurn();}
    catch(e){if(token===this.epoch){this.state.phase='setup-error';this.state.error='Scoring could not prepare this match: '+e.message;this.changed();}}
  }
  nextTurn(){
    if(!['preparing','result'].includes(this.state.phase)||this.state.result||this.state.completed.length>=ROUND_LIMIT)return;
    this.epoch++;this.state.phase='choosing';this.state.turn=this.state.completed.length+1;this.state.human=null;this.state.ai=null;this.state.aiStatus='thinking';this.state.error=null;this.changed();this.chooseAI();
  }
  async chooseAI(){
    const token=this.epoch;this.state.aiStatus='thinking';this.state.error=null;this.changed();
    // A copy of public completed rounds is the ONLY match data supplied to the AI.
    const completed=this.state.completed.map(r=>({human:{...r.human},ai:{...r.ai}}));
    try{const raw=await this.ai(completed);if(token!==this.epoch||this.state.phase!=='choosing')return;
      this.state.ai=validateWord(raw,completed.map(r=>r.ai.word));this.state.aiStatus='locked';this.changed();this.resolve();
    }catch(e){if(token!==this.epoch||this.state.phase!=='choosing')return;this.state.ai=null;this.state.aiStatus='error';this.state.error=e.message;this.changed();}
  }
  lockHuman(raw){
    if(this.state.phase!=='choosing'||this.state.human!==null)throw Error('Your guess is already locked or this round is closed.');
    this.state.human=validateWord(raw,this.state.completed.map(r=>r.human.word));this.changed();this.resolve();
  }
  async resolve(){
    if(this.state.phase!=='choosing'||!this.state.human||!this.state.ai)return;
    const token=this.epoch,{human,ai}=this.state;this.state.phase='scoring';this.state.error=null;this.changed();
    try{
      // Exactly the two locked words are scored. No candidate search or lookahead.
      const [hr,ar]=await Promise.all([this.score(human),this.score(ai)]);
      if(token!==this.epoch||this.state.phase!=='scoring')return;
      if(![hr,ar].every(r=>Number.isInteger(r)&&r>=1))throw Error('Invalid rank result');
      const hWin=human===this.target,aWin=ai===this.target;
      if((!hWin&&hr===1)||(!aWin&&ar===1))throw Error('Non-exact word received rank one');
      this.state.completed.push({human:{word:human,...this.feedback(hWin?1:hr)},ai:{word:ai,...this.feedback(aWin?1:ar)}});
      this.state.result=hWin&&aWin?'draw':hWin?'human':aWin?'ai':this.state.completed.length>=ROUND_LIMIT?'limit':null;
      this.state.phase=this.state.result?'finished':'result';this.state.error=null;this.changed();
    }catch(e){if(token===this.epoch&&this.state.phase==='scoring'){this.state.phase='score-error';this.state.error='Scoring failed. Both guesses remain locked; retry scoring. '+e.message;this.changed();}}
  }
  retry(){if(this.state.phase==='score-error'){this.state.phase='choosing';this.resolve();}else if(this.state.phase==='choosing'&&this.state.aiStatus==='error')this.chooseAI();}
  reveal(){if(['idle','finished','revealed'].includes(this.state.phase))return;this.epoch++;this.state.phase='revealed';this.state.result='revealed';this.state.human=null;this.state.ai=null;this.state.aiStatus='cancelled';this.state.error=null;this.changed();}
  cancel(){this.epoch++;this.state={phase:'idle',completed:[],result:null,human:null,ai:null,aiStatus:'waiting',error:null,turn:1};this.changed();}
  best(player){return this.state.completed.map(r=>r[player]).reduce((b,g)=>!b||(g.rank??({'1':1,'2-10':2,'11-30':11,'31-80':31,'81+':81}[g.range]))<(b.rank??({'1':1,'2-10':2,'11-30':11,'31-80':31,'81+':81}[b.range]))?g:b,null);}
}
const api={Match,normalize,validateWord,ROUND_LIMIT};if(typeof module!=='undefined')module.exports=api;else root.WordMatch=api;
})(globalThis);

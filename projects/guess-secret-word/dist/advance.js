(function(root){
// One timer per completed pair; tokens also reject callbacks already queued at cancellation.
function createRoundAdvancer({advance,delay=2000,schedule=setTimeout,cancel=clearTimeout}){
 let pending=null,generation=0;
 function clear(){generation++;if(pending)cancel(pending.timer);pending=null;}
 function eligible(match,paused){return match&&!paused&&match.state.phase==='result'&&!match.state.result&&!match.state.error&&match.state.completed.length<10;}
 return {clear,update(match,{paused=false}={}){
   if(!eligible(match,paused)){clear();return;}
   const epoch=match.epoch,count=match.state.completed.length;
   if(pending&&pending.match===match&&pending.epoch===epoch&&pending.count===count)return;
   clear();const token=generation;
   pending={match,epoch,count,timer:schedule(()=>{
     if(token!==generation||!pending||!eligible(match,false)||match.epoch!==epoch||match.state.completed.length!==count)return;
     pending=null;generation++;advance(match);
   },delay)};
 }};
}
const api={createRoundAdvancer};if(typeof module!=='undefined')module.exports=api;else root.RoundAdvance=api;
})(globalThis);

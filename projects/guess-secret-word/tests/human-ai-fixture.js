// Never shipped in dist. Keep the real bounded output-validation/retry implementation.
(function(){
 const Runtime=window.LocalOpponent;
 window.fixture={queue:[],keepLate:false,loads:0,requests:[],release(raw){const item=this.queue.shift();if(!item)throw Error('No pending simulated response');raw instanceof Error?item.reject(raw):item.resolve(raw);}};
 window.LocalOpponent=class extends Runtime{
   async load(){this.ready=true;fixture.loads++;return 0;}
   request(payload){fixture.requests.push(payload);return new Promise((resolve,reject)=>fixture.queue.push({resolve,reject,owner:this}));}
   stop(){this.ready=false;if(fixture.keepLate)return;const discarded=fixture.queue.filter(r=>r.owner===this);fixture.queue=fixture.queue.filter(r=>r.owner!==this);for(const p of discarded)p.reject(Error('Simulated request cancelled'));}
 };
 // Old single-player state must not be loaded into a competitive match.
 try{sessionStorage.setItem('1337-round-event-english-v1',JSON.stringify({target:'forest',hints:3,won:true,guesses:[{word:'forest',rank:1}]}));}catch{}
})();

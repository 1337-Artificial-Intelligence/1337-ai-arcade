(function(root) {
  const WORDS=Object.freeze(['ocean','forest','music','coffee','mountain','garden','pizza','bicycle','library','moon','camera','bread','football','train','rainbow','honey','bridge','elephant','computer','umbrella']);
  const GROUPS = {
    nature:'ocean sea river beach lake water wave island coast sand shell fish whale shark dolphin coral boat ship forest tree leaf branch root wood flower garden grass plant seed soil mountain hill valley rock stone cave desert field farm earth sky sun moon star planet space cloud rain snow ice wind storm rainbow fire smoke air light shadow',
    animals:'elephant lion tiger bear wolf fox dog cat horse cow sheep goat pig rabbit mouse bird eagle owl duck chicken bee butterfly spider ant snake frog turtle insect animal pet zoo',
    food:'coffee tea milk juice drink cup glass bottle bread pizza rice pasta potato tomato carrot onion apple banana orange lemon grape strawberry peach pear fruit vegetable cheese butter egg meat soup salad sandwich cake biscuit chocolate sugar salt pepper honey bean nut food kitchen plate bowl spoon fork knife oven breakfast lunch dinner restaurant',
    travel:'bicycle train car bus taxi truck plane airport station road street path bridge tunnel wheel engine pedal seat ticket journey travel map city town village country park school library hospital shop market house home room door window wall roof floor bed chair table desk lamp clock key bag shoe coat shirt hat umbrella',
    culture:'music song sound voice rhythm melody guitar piano drum violin radio headphones dance art paint colour picture photo camera film story book paper pen pencil letter word language poem game toy football sport ball goal team player match friend family child parent teacher student club party festival smile laugh dream sleep love peace idea question answer memory time morning evening night day week summer winter spring autumn',
    technology:'computer keyboard screen mouse phone tablet laptop internet network website code program robot machine science number math energy battery cable button tool hammer box money coin work office lesson exercise puzzle search secret guess'
  };
  const REFERENCE=Object.freeze([...new Set(Object.values(GROUPS).join(' ').split(' '))].sort());
  const api={WORDS,REFERENCE,REFERENCE_VERSION:'event-english-v1',GROUPS};
  if(typeof module!=='undefined')module.exports=api;else root.WordData=api;
})(globalThis);

(() => {
  'use strict';
  const $=id=>document.getElementById(id);
  const video=$('sourceVideo'),canvas=$('overlay'),ctx=canvas.getContext('2d'),slider=$('timeline');
  const colors=['#56efbc','#ffaa42','#7fbaff','#ef9afa','#cbef72','#ff939d','#ffe578','#aaa8ff'];
  const bones=[[11,12],[11,13],[13,15],[12,14],[14,16],[11,23],[12,24],[23,24],[23,25],[25,27],[27,29],[29,31],[24,26],[26,28],[28,30],[30,32],[0,7],[0,8]];
  let file=null,objectUrl=null,upload=null,candidates=[],selected=new Set(),reference=0;
  let busy=false,detecting=false,manual=false,drawing=null,sequence=0,initialSeek=false;
  let trimStart=0,trimEnd=0,trimDirty=false;

  const scope=()=>document.querySelector('input[name="scope"]:checked').value;
  const quality=()=>document.querySelector('input[name="quality"]:checked').value;
  const chosen=()=>candidates.filter((_,i)=>selected.has(i));
  const inTrim=time=>time>=trimStart-.001&&time<trimEnd;
  const trimTime=fraction=>trimStart+(trimEnd-trimStart)*fraction;
  function syncTrim(){
    const start=Number($('trimStart').value),end=Number($('trimEnd').value),duration=video.duration||1;
    $('trimStartLabel').textContent=`${start.toFixed(2)}秒`;$('trimEndLabel').textContent=`${end.toFixed(2)}秒`;
    $('trimLength').textContent=`${(end-start).toFixed(2)}秒`;
    $('trimRange').style.left=`${start/duration*100}%`;$('trimRange').style.width=`${(end-start)/duration*100}%`;
    trimDirty=Math.abs(start-trimStart)>.005||Math.abs(end-trimEnd)>.005;
    $('trimHint').textContent=trimDirty?'範囲を適用すると、その区間で選手を再検出します。':'使いたい走行区間を最大2分まで選べます。';
  }
  function changeTrim(which,value){
    if(busy||detecting||!Number.isFinite(video.duration))return;
    const gap=Math.min(.25,video.duration);
    let start=Number($('trimStart').value),end=Number($('trimEnd').value);
    if(which==='start'){start=Math.max(0,Math.min(value,end-gap));end=Math.min(end,start+120);}
    else{end=Math.min(video.duration,Math.max(value,start+gap));start=Math.max(start,end-120);}
    $('trimStart').value=start;$('trimEnd').value=end;
    video.pause();video.currentTime=Math.min(video.duration-.01,which==='start'?start:end);
    syncTrim();update();
  }
  async function applyTrim(){
    if(busy||detecting||!file)return;
    trimStart=Number($('trimStart').value);trimEnd=Number($('trimEnd').value);syncTrim();
    video.pause();manual=false;
    // A registered reference outside the new clip cannot be used safely.
    if(candidates.some(person=>!(person.anchors||[person]).some(anchor=>inTrim(anchor.time))))resetCandidates();
    else candidates=candidates.map(person=>{
      if(inTrim(person.time))return person;
      const anchor=(person.anchors||[person]).find(anchor=>inTrim(anchor.time));
      return {...person,...anchor,skeleton:null};
    });
    const saved=candidates.find((_,index)=>selected.has(index))||candidates[0];
    const time=saved&&inTrim(saved.time)?saved.time:trimTime(.45);
    reference=time;
    if(Math.abs(video.currentTime-time)>.015){pendingInitialDetect=true;video.currentTime=time;}
    else await detectPeople(true,true);
    update();
  }
  const timeLabel=value=>{const s=Math.max(0,Math.floor(value||0));return `${Math.floor(s/60)}:${String(s%60).padStart(2,'0')}`;};
  function clothingSignature(person,image){
    const [x,y,w,h]=person.box;
    const torso=person.skeleton?.slice(11,25).filter((_,i)=>[0,1,12,13].includes(i)).filter(j=>j[2]>.45);
    let left=x+w*.25,right=x+w*.75,top=y+h*.23,bottom=y+h*.49;
    if(torso?.length===4){
      left=Math.min(...torso.map(j=>j[0]));right=Math.max(...torso.map(j=>j[0]));
      top=Math.min(...torso.map(j=>j[1]));bottom=Math.max(...torso.map(j=>j[1]));
    }
    if(right-left<3||bottom-top<3)return null;
    const sample=document.createElement('canvas');sample.width=12;sample.height=12;
    const context=sample.getContext('2d',{willReadFrequently:true});
    context.drawImage(image,left,top,right-left,bottom-top,0,0,12,12);
    const pixels=context.getImageData(0,0,12,12).data,hist=Array(18).fill(0);
    for(let i=0;i<pixels.length;i+=4){
      const [r,g,b]=[pixels[i],pixels[i+1],pixels[i+2]],max=Math.max(r,g,b),min=Math.min(r,g,b),d=max-min;
      if(max<65){hist[0]++;continue;}
      if(d<35){hist[max>190?1:2]++;continue;}
      const hue=((max===r?(g-b)/d:max===g?2+(b-r)/d:4+(r-g)/d)+6)%6;
      hist[3+Math.min(14,Math.floor(hue*2.5))]++;
    }
    return hist.map(v=>v/144);
  }
  function overlap(a,b){
    const intersection=Math.max(0,Math.min(a[0]+a[2],b[0]+b[2])-Math.max(a[0],b[0]))*Math.max(0,Math.min(a[1]+a[3],b[1]+b[3])-Math.max(a[1],b[1]));
    return intersection/Math.max(1,a[2]*a[3]+b[2]*b[3]-intersection);
  }
  function matchScore(old,person){
    const dt=Math.abs(old.time-person.time),iou=overlap(old.box,person.box);
    if(dt<.16)return iou>.42?1+iou:0;
    if(!old.appearance||!person.appearance)return 0;
    const similarity=old.appearance.reduce((sum,v,i)=>sum+Math.sqrt(v*person.appearance[i]),0);
    const [ax,ay,aw,ah]=old.box,[bx,by,bw,bh]=person.box;
    const distance=Math.hypot(ax+aw/2-bx-bw/2,ay+ah/2-by-bh/2)/Math.max(ah,bh,1);
    if(dt<.6&&similarity>.79&&distance<.8)return similarity+.18*Math.max(0,1-distance);
    if(similarity>.95&&dt<3&&distance<Math.min(4,1+dt*1.5))return similarity;
    return 0;
  }
  function mergeCandidates(found){
    const previous=candidates.slice(),used=new Set();
    const matches=[];
    for(let j=0;j<found.length;j++){
      const scores=previous.map((old,i)=>({i,score:matchScore(old,found[j])})).sort((a,b)=>b.score-a.score);
      if(scores[0]?.score>0&&scores[0].score-(scores[1]?.score||0)>.12)matches.push({j,...scores[0]});
    }
    matches.sort((a,b)=>b.score-a.score);
    const accepted=new Set();
    for(const {j,i} of matches){
      if(used.has(i))continue;
      const rival=matches.find(m=>m.i===i&&m.j!==j);
      if(rival&&matches.find(m=>m.j===j).score-rival.score<.12)continue;
      const old=previous[i],person=found[j];
      candidates[i]={...person,anchors:old.anchors||[{box:old.box,time:old.time}]};
      used.add(i);accepted.add(j);
    }
    const sameScene=!previous.length||previous.some(old=>Math.abs(old.time-(found[0]?.time??old.time))<.16);
    for(let j=0;sameScene&&j<found.length&&candidates.length<8;j++)if(!accepted.has(j)){
      if(previous.some(old=>matchScore(old,found[j])>0))continue;
      // Do not assign an existing number to uncertain detections.
      candidates.push({...found[j],anchors:[{box:found[j].box,time:found[j].time}]});
    }
  }
  function message(text,error=false){$('message').textContent=text;$('message').classList.toggle('error',error);}
  function update(){
    const ready=!!(file&&video.videoWidth);
    $('generate').disabled=busy||detecting||trimDirty||!chosen().length;
    $('file').disabled=busy;
    $('detect').disabled=busy||detecting||trimDirty||!ready;
    $('more').disabled=busy||detecting||trimDirty||!ready;
    $('manual').disabled=busy||detecting||trimDirty||!ready;
    $('play').disabled=busy||!ready;slider.disabled=busy||!ready;
    $('all').disabled=busy||detecting||trimDirty||!candidates.length; $('clear').disabled=busy||detecting||!selected.size;
    for(const id of ['trimStart','trimEnd','setTrimStart','setTrimEnd','applyTrim','resetTrim'])$(id).disabled=busy||detecting||!ready;
    document.querySelectorAll('input[name="scope"],input[name="mode"],input[name="quality"]').forEach(node=>node.disabled=busy);
    $('count').textContent=`${selected.size}人選択`;
    $('manual').classList.toggle('manual-active',manual);
    $('manual').textContent=manual?'手動指定中':selected.size===1?`選手${[...selected][0]+1}の位置を修正`:'手動で囲む';
    const list=$('runners');list.replaceChildren();
    candidates.forEach((candidate,i)=>{
      const button=document.createElement('button');button.type='button';button.className='runner';
      button.textContent=`選手${i+1}`;button.disabled=busy||detecting||trimDirty;button.classList.toggle('active',selected.has(i));
      button.setAttribute('aria-pressed',String(selected.has(i)));button.addEventListener('click',()=>toggle(i));list.append(button);
    });
    draw();
  }
  function toggle(index){
    if(busy||detecting||trimDirty)return;
    if(scope()==='one'){selected.clear();selected.add(index);}
    else if(selected.has(index))selected.delete(index);else selected.add(index);
    reference=(candidates[index].anchors?.at(-1)||candidates[index]).time;
    if(inTrim(candidates[index].time)&&Math.abs(video.currentTime-candidates[index].time)>.16){video.pause();video.currentTime=candidates[index].time;}
    message(selected.size?`${selected.size}人を選択しました。動画を生成できます。`:'映像の選手をタップしてください。');update();
  }
  function tagPositions(){
    const radius=17*canvas.width/Math.max(canvas.clientWidth,1),placed=[];
    return candidates.map(person=>{
      if(Math.abs(video.currentTime-person.time)>.16)return null;
      const [x,y,w,h]=person.box;
      const head=person.skeleton?.[0];
      const baseX=head&&head[2]>.4?head[0]:x+w/2;
      const baseY=Math.max(radius,y-radius*.7);
      let cx=Math.max(radius,Math.min(canvas.width-radius,baseX)),cy=baseY;
      const offsets=[[0,0],[-1,0],[1,0],[0,-1],[0,1],[-1,1],[1,1],[-2,0],[2,0],[0,2],[-2,1],[2,1],[0,3]];
      for(const [dx,dy] of offsets){
        const px=Math.max(radius,Math.min(canvas.width-radius,baseX+dx*2.4*radius));
        const py=Math.max(radius,Math.min(canvas.height-radius,baseY+dy*2.4*radius));
        if(!placed.some(tag=>(tag.x-px)**2+(tag.y-py)**2<(2.3*radius)**2)){cx=px;cy=py;break;}
      }
      const tag={x:cx,y:cy,radius,headX:baseX,headY:head?.[1]??y};placed.push(tag);return tag;
    });
  }
  function draw(){
    ctx.clearRect(0,0,canvas.width,canvas.height);
    if(!video.videoWidth)return;
    const ratio=canvas.width/Math.max(canvas.clientWidth,1);
    const tags=tagPositions();
    for(let i=0;i<candidates.length;i++){
      const person=candidates[i];
      if(Math.abs(video.currentTime-person.time)>.16)continue;
      const [x,y,w,h]=person.box,active=selected.has(i);
      ctx.strokeStyle=colors[i];ctx.fillStyle=colors[i];ctx.lineWidth=(active?4:2.5)*ratio;ctx.lineCap='round';ctx.lineJoin='round';
      if(person.skeleton){
        const joints=person.skeleton;
        for(const [a,b] of bones){if(!joints[a]||!joints[b]||Math.min(joints[a][2],joints[b][2])<.30)continue;ctx.beginPath();ctx.moveTo(joints[a][0],joints[a][1]);ctx.lineTo(joints[b][0],joints[b][1]);ctx.stroke();}
        for(const index of [0,11,12,13,14,15,16,23,24,25,26,27,28]){const joint=joints[index];if(!joint||joint[2]<.30)continue;ctx.beginPath();ctx.arc(joint[0],joint[1],(active?3.3:2.5)*ratio,0,Math.PI*2);ctx.fill();}
        if(active){ctx.setLineDash([5*ratio,4*ratio]);ctx.lineWidth=1.2*ratio;ctx.strokeRect(x,y,w,h);ctx.setLineDash([]);}
      }else{ctx.strokeRect(x,y,w,h);}
      const tag=tags[i],radius=tag.radius;
      ctx.strokeStyle=colors[i];ctx.lineWidth=2*ratio;ctx.beginPath();ctx.moveTo(tag.x,tag.y);ctx.lineTo(tag.headX,tag.headY);ctx.stroke();
      ctx.fillStyle=active?colors[i]:'#102c32';ctx.beginPath();ctx.arc(tag.x,tag.y,radius,0,Math.PI*2);ctx.fill();
      ctx.strokeStyle=colors[i];ctx.lineWidth=3*ratio;ctx.stroke();
      ctx.fillStyle=active?'#102c32':'#fff';ctx.font=`bold ${16*ratio}px sans-serif`;ctx.textAlign='center';ctx.textBaseline='middle';ctx.fillText(String(i+1),tag.x,tag.y);
    }
    if(drawing&&drawing.box){ctx.strokeStyle='#ffe578';ctx.lineWidth=3*ratio;ctx.strokeRect(...drawing.box);}
  }
  function point(event){const r=canvas.getBoundingClientRect();return [Math.max(0,Math.min(canvas.width,(event.clientX-r.left)*canvas.width/r.width)),Math.max(0,Math.min(canvas.height,(event.clientY-r.top)*canvas.height/r.height))];}
  function boxBetween(a,b){return [Math.min(a[0],b[0]),Math.min(a[1],b[1]),Math.abs(a[0]-b[0]),Math.abs(a[1]-b[1])];}
  function resetCandidates(){candidates=[];selected.clear();reference=video.currentTime;update();}
  function initialFrame(){
    if(!initialSeek)return;initialSeek=false;
    if(trimEnd-trimStart>.2){video.currentTime=trimTime(.45);return;}
    pendingInitialDetect=false;detectPeople(true,true);
  }
  let pendingInitialDetect=false;
  video.addEventListener('loadedmetadata',()=>{
    const w=video.videoWidth,h=video.videoHeight;if(!w||!h)return;
    canvas.width=w;canvas.height=h;$('stage').style.aspectRatio=`${w}/${h}`;
    canvas.hidden=false;slider.max=video.duration;$('time').textContent=`0:00 / ${timeLabel(video.duration)}`;
    trimStart=0;trimEnd=Math.min(video.duration,120);
    for(const id of ['trimStart','trimEnd'])$(id).max=video.duration;
    $('trimStart').value=trimStart;$('trimEnd').value=trimEnd;$('trimPanel').hidden=false;syncTrim();
    update();
  });
  video.addEventListener('loadeddata',()=>{if(initialSeek){pendingInitialDetect=true;initialFrame();}});
  video.addEventListener('seeked',()=>{draw();if(pendingInitialDetect){pendingInitialDetect=false;detectPeople(true,true);}});
  video.addEventListener('timeupdate',()=>{if(!video.paused&&!trimDirty&&video.currentTime>=trimEnd)video.pause();slider.value=video.currentTime;$('time').textContent=`${timeLabel(video.currentTime)} / ${timeLabel(video.duration)}`;draw();});
  video.addEventListener('play',()=>{$('play').textContent='Ⅱ';});
  video.addEventListener('pause',()=>{$('play').textContent='▶';});
  video.addEventListener('error',()=>{message('この形式をブラウザで再生できません。MP4動画をお試しください。',true);});
  $('play').addEventListener('click',()=>{if(video.paused){if(!trimDirty&&!inTrim(video.currentTime))video.currentTime=trimStart;video.play().catch(()=>{});}else video.pause();});
  slider.addEventListener('input',()=>{video.pause();video.currentTime=Number(slider.value);});
  $('trimStart').addEventListener('input',event=>changeTrim('start',Number(event.target.value)));
  $('trimEnd').addEventListener('input',event=>changeTrim('end',Number(event.target.value)));
  $('setTrimStart').addEventListener('click',()=>changeTrim('start',video.currentTime));
  $('setTrimEnd').addEventListener('click',()=>changeTrim('end',video.currentTime));
  $('applyTrim').addEventListener('click',applyTrim);
  $('resetTrim').addEventListener('click',()=>{$('trimStart').value=0;$('trimEnd').value=Math.min(video.duration,120);applyTrim();});

  async function detectPeople(thorough=false,autoScene=false){
    if(!file||video.readyState<2||busy||detecting||trimDirty)return;
    if(!inTrim(video.currentTime)){pendingInitialDetect=true;video.currentTime=trimTime(.45);return;}
    video.pause();manual=false;detecting=true;const serial=++sequence;let at=video.currentTime;
    const wasEmpty=!candidates.length;
    $('videoHint').textContent='この場面に映る選手を探しています…';message('選手を自動検出中…');update();
    try{
      async function recognize(expanded){
        const image=document.createElement('canvas');const ratio=Math.min(1,1280/Math.max(video.videoWidth,video.videoHeight));
        image.width=Math.round(video.videoWidth*ratio);image.height=Math.round(video.videoHeight*ratio);
        image.getContext('2d').drawImage(video,0,0,image.width,image.height);
        const blob=await new Promise(resolve=>image.toBlob(resolve,'image/jpeg',.8));
        const form=new FormData();form.append('frame',blob,'frame.jpg');if(expanded)form.append('thorough','1');
        const response=await fetch('/api/detect',{method:'POST',body:form});const data=await response.json();
        if(!response.ok)throw new Error(data.error||'選手を検出できませんでした。');return data;
      }
      function seekTo(time){return new Promise((resolve,reject)=>{
        if(Math.abs(video.currentTime-time)<.05){resolve();return;}
        let timer;const done=()=>{clearTimeout(timer);video.removeEventListener('seeked',done);resolve();};
        video.addEventListener('seeked',done,{once:true});timer=setTimeout(()=>{video.removeEventListener('seeked',done);reject(new Error('動画の場面を読み込めませんでした。'));},4000);video.currentTime=time;
      });}
      const expanded=thorough===true||scope()==='multi';
      let data=await recognize(expanded);
      if(!data.people.length&&trimEnd-trimStart>1){
        // Only scan neighbouring scenes when the chosen frame contains no
        // person, avoiding extra work for the usual case.
        for(const fraction of [.65,.25]){
          if(serial!==sequence)return;
          const time=trimTime(fraction);if(Math.abs(time-at)<.2)continue;
          $('videoHint').textContent='別の場面から選手を探しています…';await seekTo(time);
          at=video.currentTime;data=await recognize(false);if(data.people.length)break;
        }
      }
      if(autoScene&&wasEmpty&&data.people.length&&trimEnd-trimStart>2&&Math.max(...data.people.map(person=>person.side??.5))<.50){
        // A front/back view is often a poor reference for horizontal replay.
        // Automatically examine one nearby scene before asking the user.
        const best=data,bestTime=at;
        const rank=scene=>Math.max(...scene.people.map(person=>(person.score||0)+.38*(person.side||0)),0);
        const alternative=trimTime(at<trimTime(.5)?.65:.35);
        if(Math.abs(alternative-at)>.25){
          $('videoHint').textContent='横向きに映る場面を探しています…';await seekTo(alternative);
          const next=await recognize(expanded);
          if(serial!==sequence)return;
          if(rank(next)>rank(best)+.04){data=next;at=video.currentTime;}
          else{await seekTo(bestTime);data=best;at=bestTime;}
        }
      }
      if(serial!==sequence)return;
      const sx=video.videoWidth/data.width,sy=video.videoHeight/data.height;
      const found=data.people.map(person=>({box:person.box.map((value,i)=>value*(i%2===0?sx:sy)),skeleton:person.skeleton?.map(([x,y,visibility])=>[x*sx,y*sy,visibility]),score:person.score,time:at}));
      found.forEach(person=>person.appearance=clothingSignature(person,video));
      mergeCandidates(found);
      if(wasEmpty)reference=at;
      const visible=candidates.filter(person=>Math.abs(person.time-at)<.16).length;
      $('videoHint').textContent=visible?`${visible}人を認識しました。登録済みの番号は維持しています。`:'この場面で登録済みの選手を確認できませんでした。番号は維持しています。';
      message(selected.size?`${selected.size}人の選択を保持しています。そのまま生成できます。`:visible?'どの選手を追尾しますか？ 番号をタップしてください。':'選手を認識できませんでした。別の場面を選んでください。');
    }catch(error){if(serial===sequence){message(error.message,true);$('videoHint').textContent='別の場面で再検出するか、手動で囲んでください。';}}
    finally{if(serial===sequence){detecting=false;update();}}
  }
  $('detect').addEventListener('click',()=>detectPeople(false));
  $('more').addEventListener('click',()=>detectPeople(true));
  $('manual').addEventListener('click',()=>{manual=!manual;video.pause();$('videoHint').textContent=manual?(selected.size===1?`選手${[...selected][0]+1}の全身を囲んで、同じ番号の位置を修正します。`:'選手の頭から足までドラッグして囲んでください。'):'検出した選手をタップして選択できます。';update();});
  canvas.addEventListener('pointerdown',event=>{
    if(!file||busy||detecting||trimDirty||!inTrim(video.currentTime))return;
    video.pause();canvas.setPointerCapture(event.pointerId);drawing={start:point(event),box:null};event.preventDefault();
  });
  canvas.addEventListener('pointermove',event=>{if(drawing&&manual){drawing.box=boxBetween(drawing.start,point(event));draw();}});
  canvas.addEventListener('pointerup',event=>{
    if(!drawing)return;
    const p=point(event),box=boxBetween(drawing.start,p);drawing=null;
    if(manual){
      if(box[2]<8||box[3]<12){message('全身を囲むようにドラッグしてください。',true);draw();return;}
      if(selected.size===1){
        const index=[...selected][0],time=video.currentTime,old=candidates[index];
        const person={box,time};
        const anchors=(old.anchors||[{box:old.box,time:old.time}]).filter(anchor=>Math.abs(anchor.time-time)>.16);
        candidates[index]={...person,appearance:clothingSignature(person,video),anchors:[...anchors,{box,time}]};
        reference=time;manual=false;message(`選手${index+1}の位置を修正しました。`);update();return;
      }
      if(candidates.length>=8){message('選手は8人までです。再検出または選択解除後に指定してください。',true);return;}
      const person={box,time:video.currentTime};person.appearance=clothingSignature(person,video);
      candidates.push(person);reference=video.currentTime;toggle(candidates.length-1);return;
    }
    const tags=tagPositions();
    const hits=candidates.map((person,i)=>{const tag=tags[i];if(!tag)return null;const [x,y,w,h]=person.box;const distance=(p[0]-tag.x)**2+(p[1]-tag.y)**2;const tagHit=distance<=(tag.radius*1.45)**2;const joints=person.skeleton?.filter(j=>j[2]>.3)||[];const bodyDistance=joints.length?Math.min(...joints.map(j=>(p[0]-j[0])**2+(p[1]-j[1])**2)):(p[0]-x-w/2)**2+(p[1]-y-h/2)**2;return {person,i,tagHit,distance,bodyDistance,inside:p[0]>=x&&p[0]<=x+w&&p[1]>=y&&p[1]<=y+h};}).filter(hit=>hit&&(hit.tagHit||hit.inside));
    if(hits.length){hits.sort((a,b)=>Number(b.tagHit)-Number(a.tagHit)||(a.tagHit?a.distance-b.distance:a.bodyDistance-b.bodyDistance));toggle(hits[0].i);}
    else message('選手の枠をタップするか、この場面を検出してください。');
  });
  canvas.addEventListener('pointercancel',()=>{drawing=null;draw();});
  $('all').addEventListener('click',()=>{document.querySelector('input[name="scope"][value="multi"]').checked=true;selected=new Set(candidates.map((_,i)=>i));update();});
  $('clear').addEventListener('click',()=>{selected.clear();update();});
  document.querySelectorAll('input[name="scope"]').forEach(node=>node.addEventListener('change',()=>{if(scope()==='one'&&selected.size>1)selected=new Set([[...selected][0]]);message('追尾する選手の番号をタップしてください。');update();}));

  $('file').addEventListener('change',event=>{
    const next=event.target.files[0];if(!next)return;
    if(next.size>120*1024*1024){message('動画は120MB以下にしてください。',true);return;}
    sequence++;detecting=false;file=next;upload=null;manual=false;trimStart=0;trimEnd=0;trimDirty=false;$('trimPanel').hidden=true;resetCandidates();initialSeek=true;pendingInitialDetect=false;
    $('resultPanel').hidden=true;$('resultVideo').removeAttribute('src');$('progressBox').hidden=true;
    if(objectUrl)URL.revokeObjectURL(objectUrl);
    objectUrl=URL.createObjectURL(file);video.preload='auto';video.src=objectUrl;video.hidden=false;canvas.hidden=true;$('empty').hidden=true;
    message('動画を読み込んでいます…');update();
  });
  async function sendVideo(){
    if(upload)return upload;
    $('stageLabel').textContent='動画を送信中';message('動画をアップロードしています…');
    const form=new FormData();form.append('video',file);
    const data=await new Promise((resolve,reject)=>{
      const xhr=new XMLHttpRequest();xhr.open('POST','/api/upload');xhr.responseType='json';
      xhr.upload.onprogress=event=>{if(event.lengthComputable){const percent=Math.round(event.loaded/event.total*100);$('stageLabel').textContent=`動画を送信中 ${percent}%`;}};
      xhr.onload=()=>{if(xhr.status>=200&&xhr.status<300&&xhr.response)resolve(xhr.response);else reject(new Error(xhr.response?.error||'動画を送信できませんでした。'));};
      xhr.onerror=()=>reject(new Error('通信が切れました。もう一度生成を押してください。'));
      xhr.send(form);
    });
    upload=data;return data;
  }
  async function poll(job,mode,q){
    let connectionErrors=0;
    for(;;){
      let status;
      try{
        const response=await fetch(`/api/jobs/${encodeURIComponent(job)}`,{cache:'no-store'});
        if(response.status===404)throw new Error('処理の有効期限が切れました。再生成してください。');
        if(!response.ok)throw new Error('一時的な通信エラー');
        status=await response.json();connectionErrors=0;
      }catch(error){
        if(error.message.includes('有効期限')||++connectionErrors>=5)throw error;
        $('stageLabel').textContent='サーバーに再接続中…';await new Promise(resolve=>setTimeout(resolve,3000));continue;
      }
      $('stageLabel').textContent=status.stage;$('percent').textContent=`${status.progress}%`;$('progress').value=status.progress;
      if(status.state==='error')throw new Error(status.error||'動画の生成に失敗しました。');
      if(status.state==='done'){
        $('resultVideo').src=status.video;$('download').href=`${status.video}?download=1`;
        const outputMode=status.output_mode||mode;
        if(outputMode==='profile'){
          $('resultNote').textContent='真横に近い実写の走りを繰り返し、背景を流して追尾映像に合成しました。';
        }else{
        $('resultNote').textContent=outputMode==='natural'?`実写の走りを繰り返して合成した${q==='fast'?'30':'60'}fpsの動画です。`:mode==='natural'?'横向きの骨格を十分に取得できなかったため、元の映像を使った実写追尾に切り替えました。':'元の走りを順番どおりに使い、選手を追うカメラの動きを滑らかにしました。';
        }
        $('resultPanel').hidden=false;$('resultPanel').scrollIntoView({behavior:'smooth',block:'start'});message('完成しました。動画を再生・保存できます。');return;
      }
      await new Promise(resolve=>setTimeout(resolve,1500));
    }
  }
  $('generate').addEventListener('click',async()=>{
    const people=chosen();if(!people.length||busy||trimDirty)return;
    const mode=document.querySelector('input[name="mode"]:checked').value,q=quality();
    busy=true;video.pause();update();$('progressBox').hidden=false;$('progress').value=0;$('percent').textContent='0%';
    try{
      async function start(){const data=await sendVideo();const frame=time=>Math.min(data.frames-1,Math.max(0,Math.round(time*data.fps)));
        const sx=data.width/video.videoWidth,sy=data.height/video.videoHeight;
        const start=Math.max(0,Math.min(data.frames-2,Math.round(trimStart*data.fps)));
        const end=Math.max(start+2,Math.min(data.frames,Math.round(trimEnd*data.fps)));
        const body={upload:data.upload,runners:people.map(person=>(person.anchors||[person]).filter(anchor=>inTrim(anchor.time)).map(anchor=>({frame:Math.min(end-1,Math.max(start,frame(anchor.time))),box:anchor.box.map((value,index)=>value*(index%2===0?sx:sy))}))),mode,quality:q,reference:frame(reference),trim:[start,end]};
        return fetch('/api/generate',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});}
      let send=await start();if(send.status===404){upload=null;send=await start();}
      const result=await send.json();if(!send.ok){if(send.status===404)upload=null;throw new Error(result.error||'生成を開始できませんでした。');}
      message('動画を生成しています。');await poll(result.job,mode,q);
    }catch(error){message(error.message,true);$('stageLabel').textContent='処理を終了しました';}
    finally{busy=false;update();}
  });
  update();
})();

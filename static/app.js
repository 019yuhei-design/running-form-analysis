(() => {
  'use strict';
  const byId = id => document.getElementById(id);
  const video = byId('sourceVideo');
  const canvas = byId('overlay');
  const ctx = canvas.getContext('2d');
  const slider = byId('timeline');
  const runnerColors = ['#65ffd6','#ffaa42','#7fbaff','#ef9afa','#cbef72','#ff939d','#ffe578','#aaa8ff'];
  const runners = Array.from({length:8}, () => new Map());
  let current = 0, meta = null, uploadToken = null, objectUrl = null, drawing = null, busy = false;

  function currentFrame() {
    return meta ? Math.min(meta.frames-1, Math.max(0, Math.round(video.currentTime*meta.fps))) : 0;
  }
  function timeLabel(seconds) {
    const s = Math.max(0,Math.floor(seconds || 0));
    return `${Math.floor(s/60)}:${String(s%60).padStart(2,'0')}`;
  }
  function setMessage(text,error=false) {
    const el=byId('message'); el.textContent=text; el.classList.toggle('error',error);
  }
  function chosen() {
    const scope=document.querySelector('input[name="scope"]:checked').value;
    return scope==='one' ? (runners[current].size ? [runners[current]] : []) : runners.filter(r=>r.size);
  }
  function updateButtons() {
    byId('generate').disabled=busy||!uploadToken||!chosen().length;
    byId('file').disabled=busy;
    byId('next').disabled=busy||!meta||runners.every(r=>r.size);
    byId('clear').disabled=busy||!runners[current].size;
    byId('play').disabled=!meta||busy;
    slider.disabled=!meta||busy;
    document.querySelectorAll('input[name="scope"],input[name="mode"]').forEach(input=>input.disabled=busy);
  }
  function renderRunners() {
    const container=byId('runners'); container.replaceChildren();
    runners.forEach((runner,index)=>{
      const button=document.createElement('button'); button.type='button'; button.className='runner';
      button.textContent=`選手${index+1}`; button.disabled=busy;
      button.classList.toggle('active',index===current); button.classList.toggle('marked',runner.size>0);
      button.setAttribute('aria-pressed',String(index===current));
      button.addEventListener('click',()=>{current=index;renderRunners();draw();});
      container.append(button);
    });
    byId('count').textContent=`${runners.filter(r=>r.size).length} / 8人`;
    byId('oneLabel').textContent=`選手${current+1}だけ`;
    updateButtons();
  }
  function boxAt(runner,frame) {
    if (runner.has(frame)) return runner.get(frame);
    let found=null,distance=Infinity;
    for (const [position,box] of runner) {
      const delta=Math.abs(position-frame);
      if (delta<distance) { distance=delta; found=box; }
    }
    // Only show a registered reference near the current video position.
    return distance<=1 ? found : null;
  }
  function drawBox(box,index,preview=false) {
    const [x,y,w,h]=box;
    const scale=canvas.width/Math.max(1,canvas.clientWidth);
    ctx.strokeStyle=runnerColors[index]; ctx.fillStyle=runnerColors[index];
    ctx.lineWidth=(index===current?3:2)*scale;
    ctx.setLineDash(preview?[6*scale,4*scale]:[]);
    ctx.strokeRect(x,y,w,h); ctx.setLineDash([]);
    ctx.font=`bold ${Math.max(13,13*scale)}px sans-serif`;
    const label=String(index+1), labelWidth=ctx.measureText(label).width+12*scale;
    const labelY=Math.max(0,y-22*scale);
    ctx.fillRect(x,labelY,labelWidth,21*scale);
    ctx.fillStyle='#102c32'; ctx.fillText(label,x+6*scale,labelY+15*scale);
  }
  function draw() {
    ctx.clearRect(0,0,canvas.width,canvas.height);
    if(!meta)return;
    const frame=currentFrame();
    runners.forEach((runner,index)=>{const box=boxAt(runner,frame); if(box)drawBox(box,index);});
    if(drawing&&drawing.box)drawBox(drawing.box,current,true);
  }
  function videoPosition(event) {
    const rect=canvas.getBoundingClientRect();
    return [Math.max(0,Math.min(canvas.width,(event.clientX-rect.left)*canvas.width/rect.width)),
      Math.max(0,Math.min(canvas.height,(event.clientY-rect.top)*canvas.height/rect.height))];
  }
  function normalizedBox(a,b) {
    return [Math.min(a[0],b[0]),Math.min(a[1],b[1]),Math.abs(a[0]-b[0]),Math.abs(a[1]-b[1])];
  }
  canvas.addEventListener('pointerdown',event=>{
    if(!meta||busy)return;
    video.pause();canvas.setPointerCapture(event.pointerId);
    drawing={start:videoPosition(event),frame:currentFrame(),box:null};
    byId('stage').classList.add('dragging'); event.preventDefault();
  });
  canvas.addEventListener('pointermove',event=>{
    if(!drawing)return;
    drawing.box=normalizedBox(drawing.start,videoPosition(event));draw();
  });
  canvas.addEventListener('pointerup',event=>{
    if(!drawing)return;
    let box=normalizedBox(drawing.start,videoPosition(event));
    if(box[2]<10||box[3]<12) {
      const [x,y]=drawing.start,w=canvas.width*.12,h=canvas.height*.32;
      box=[Math.max(0,Math.min(canvas.width-w,x-w/2)),Math.max(0,Math.min(canvas.height-h,y-h/2)),w,h];
    }
    runners[current].set(drawing.frame,box);
    drawing=null; byId('stage').classList.remove('dragging');
    byId('videoHint').textContent=`選手${current+1}を登録しました。必要なら別の時点でも全身を囲んでください。`;
    setMessage('出力対象と映像の種類を選んで、生成できます。'); renderRunners(); draw();
  });
  canvas.addEventListener('pointercancel',()=>{drawing=null;byId('stage').classList.remove('dragging');draw();});
  byId('next').addEventListener('click',()=>{
    const index=runners.findIndex(r=>!r.size);if(index>=0){current=index;renderRunners();draw();}
  });
  byId('clear').addEventListener('click',()=>{runners[current].clear();renderRunners();draw();});
  document.querySelectorAll('input[name="scope"],input[name="mode"]').forEach(input=>input.addEventListener('change',updateButtons));
  byId('play').addEventListener('click',()=>{if(video.paused)video.play().catch(()=>{});else video.pause();});
  video.addEventListener('play',()=>{byId('play').textContent='Ⅱ';});
  video.addEventListener('pause',()=>{byId('play').textContent='▶';});
  video.addEventListener('timeupdate',()=>{slider.value=video.currentTime;byId('time').textContent=`${timeLabel(video.currentTime)} / ${timeLabel(video.duration)}`;draw();});
  video.addEventListener('seeked',draw);
  slider.addEventListener('input',()=>{video.currentTime=Number(slider.value);});
  video.addEventListener('loadedmetadata',()=>{
    if(video.videoWidth&&video.videoHeight)byId('stage').style.aspectRatio=`${video.videoWidth}/${video.videoHeight}`;
    slider.max=video.duration;byId('time').textContent=`0:00 / ${timeLabel(video.duration)}`;
  });
  video.addEventListener('error',()=>{if(objectUrl)setMessage('この形式をブラウザで再生できません。MP4動画を選んでください。',true);});
  byId('file').addEventListener('change',async event=>{
    const file=event.target.files[0];if(!file)return;
    if(file.size>120*1024*1024){setMessage('動画は120MB以下にしてください。',true);return;}
    busy=true;meta=null;uploadToken=null;runners.forEach(r=>r.clear());current=0;
    byId('resultPanel').hidden=true;byId('resultVideo').removeAttribute('src');
    byId('progressBox').hidden=true;
    if(objectUrl)URL.revokeObjectURL(objectUrl);
    objectUrl=URL.createObjectURL(file);video.src=objectUrl;video.hidden=false;canvas.hidden=true;byId('empty').hidden=true;
    renderRunners();setMessage('動画を読み込んでいます…');
    try{
      const form=new FormData();form.append('video',file);
      const response=await fetch('/api/upload',{method:'POST',body:form});
      const data=await response.json();if(!response.ok)throw new Error(data.error||'動画を開けませんでした。');
      meta=data;uploadToken=data.upload;canvas.width=data.width;canvas.height=data.height;canvas.hidden=false;
      byId('stage').style.aspectRatio=`${data.width}/${data.height}`;slider.max=data.duration;
      byId('videoHint').textContent='選手1の全身を囲んでください。横から映っている場面がおすすめです。';
      setMessage('選手を1人以上指定してください。');
    }catch(error){setMessage(error.message,true);}
    finally{busy=false;renderRunners();draw();}
  });
  async function poll(job,mode){
    for(;;){
      const response=await fetch(`/api/jobs/${encodeURIComponent(job)}`,{cache:'no-store'});
      if(!response.ok)throw new Error('動画の処理状況を取得できませんでした。');
      const status=await response.json();
      byId('stageLabel').textContent=status.stage;byId('percent').textContent=`${status.progress}%`;
      byId('progress').value=status.progress;
      if(status.state==='error')throw new Error(status.error||'動画の生成に失敗しました。');
      if(status.state==='done'){
        byId('resultVideo').src=status.video;byId('download').href=`${status.video}?download=1`;
        byId('resultNote').textContent=mode==='natural'?'真横に映った走りを繰り返して合成した60fpsの映像です。':'元の実写を選手に合わせて追尾・補正した映像です。';
        byId('resultPanel').hidden=false;byId('resultPanel').scrollIntoView({behavior:'smooth',block:'start'});
        setMessage('完成しました。動画を再生・保存できます。');return;
      }
      await new Promise(resolve=>setTimeout(resolve,1200));
    }
  }
  byId('generate').addEventListener('click',async()=>{
    const selected=chosen();if(!selected.length||!uploadToken||busy)return;
    const mode=document.querySelector('input[name="mode"]:checked').value;
    const body={upload:uploadToken,runners:selected.map(r=>Array.from(r,([frame,box])=>({frame,box}))),mode,reference:currentFrame()};
    busy=true;video.pause();renderRunners();byId('progressBox').hidden=false;byId('progress').value=0;
    byId('stageLabel').textContent='準備中';byId('percent').textContent='0%';setMessage('動画を生成しています。');
    try{
      const response=await fetch('/api/generate',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
      const data=await response.json();if(!response.ok)throw new Error(data.error||'生成を開始できませんでした。');
      await poll(data.job,mode);
    }catch(error){setMessage(error.message,true);byId('stageLabel').textContent='処理を終了しました';}
    finally{busy=false;renderRunners();}
  });
  renderRunners();
})();

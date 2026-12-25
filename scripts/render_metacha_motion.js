// Build a frame from three simultaneous views of the skinned geometry.
async () => {
  const {renderPose}=await import('/static/metacha-view.js');
  const {decode}=await import('/static/metacha-surface.js');
  const source=document.getElementById('canvas');
  const paper=document.createElement('canvas');
  paper.width=1600;paper.height=900;
  const ctx=paper.getContext('2d',{alpha:false});
  function label(text,x,y,size,color,bold=false,right=false){
    ctx.fillStyle=color;
    ctx.font=(bold?'600 ':'400 ')+size+'px "Segoe UI", "Microsoft YaHei", sans-serif';
    ctx.textAlign=right?'right':'left';
    ctx.fillText(text,x,y);
  }
  const mint='#65e9c4',ivory='#f0f3fb',muted='#a6b8ce';
  window.captureMotion=({probe,points,rotation,views,travel,title,info,progress,fps,frame,levels,still})=>{
    renderPose(decode(points),rotation,views,travel);
    ctx.fillStyle='#0c1220';ctx.fillRect(0,0,1600,900);
    for(const {x,y,w,h} of views){
      const bg=ctx.createRadialGradient(32+x+.48*w,90+y+.41*h,12,32+x+.48*w,90+y+.41*h,Math.max(w,h)*.72);
      bg.addColorStop(0,'#38485b');bg.addColorStop(1,'#161f2e');
      ctx.fillStyle=bg;ctx.fillRect(32+x,90+y,w,h);
    }
    ctx.drawImage(source,32,90);
    label('MetaCha',32,54,30,mint,true);
    label(title,205,54,30,ivory,true);
    label(info,1568,52,20,muted,false,true);
    for(const {x,y,label:text} of views){
      const a=50+x,b=106+y;
      ctx.fillStyle='rgba(6,14,30,.76)';
      ctx.beginPath();ctx.roundRect(a,b,108,36,8);ctx.fill();
      label(text,a+18,b+25,18,ivory,true);
    }
    const names=probe?['下颌张开','闭唇比例','伸舌','眨眼']:['下颌张开','嘴角上扬','左眼闭合','右眼闭合'];
    for(let i=0;i<levels.length;i++){
      const x=32+299*i;
      label(names[i],x,838,18,muted);
      ctx.fillStyle='#303f51';ctx.fillRect(x+90,828,126,6);
      ctx.fillStyle=mint;ctx.fillRect(x+90,828,126*levels[i],6);
      label(Math.round(levels[i]*100)+'%',x+269,838,17,ivory,false,true);
    }
    label(fps+' 帧/秒    '+(frame/fps).toFixed(2)+' s',1568,838,18,muted,false,true);
    ctx.fillStyle='#253246';ctx.fillRect(32,866,1536,4);
    ctx.fillStyle=mint;ctx.fillRect(32,866,1536*progress,4);
    return paper.toDataURL(still?'image/png':'image/jpeg',.96).split(',')[1];
  };
}

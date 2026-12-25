import * as T from 'three';

const root=document.getElementById('facePoints');
const projection=new T.Matrix4(), point=new T.Vector3();
let items=[], projected, camera, drag;

export function setPoints(list, selected, events){
  const visible=new Set(list);
  if(list.length!==items.length||items.some(item=>!visible.has(item.info))){
    items=list.map(info=>{
      const dot=document.createElement('button');
      dot.type='button';
      dot.className='facePoint'+(info.kind==='landmark'?' fine':'');
      dot.dataset.point=info.kind+'/'+info.name;
      dot.onpointerdown=e=>{
        if(e.button!==0||drag||!camera)return;
        e.preventDefault();e.stopPropagation();
        if(!events.begin(info))return;
        dot.setPointerCapture(e.pointerId);
        dot.classList.add('drag');
        drag={dot,id:e.pointerId,x:e.clientX,y:e.clientY,scale:(camera.top-camera.bottom)/camera.zoom/root.clientHeight,
              rotation:camera.quaternion.clone()};
      };
      dot.onpointermove=e=>{
        if(drag?.id!==e.pointerId||drag.dot!==dot)return;
        const dx=e.clientX-drag.x,dy=drag.y-e.clientY;
        const delta=e.altKey?new T.Vector3(0,0,dy):new T.Vector3(dx,dy,0);
        delta.multiplyScalar(drag.scale*(e.shiftKey?.2:1)).applyQuaternion(drag.rotation);
        events.move(delta.toArray());
      };
      const finish=(e,cancel)=>{
        if(drag?.id!==e.pointerId||drag.dot!==dot)return;
        drag=null;dot.classList.remove('drag');
        if(dot.hasPointerCapture(e.pointerId))dot.releasePointerCapture(e.pointerId);
        events.end(cancel);
      };
      dot.onpointerup=e=>finish(e,false);
      dot.onpointercancel=dot.onlostpointercapture=e=>finish(e,true);
      dot.onkeydown=e=>{
        if(e.key==='Escape'&&drag?.dot===dot)finish({pointerId:drag.id},true);
        if(e.key==='Enter'||e.key===' '){e.preventDefault();events.select(info)}
      };
      return {dot,info};
    });
    root.replaceChildren(...items.map(item=>item.dot));
  }
  for(const item of items){
    item.dot.classList.toggle('selected',selected(item.info));
    item.dot.setAttribute('aria-label',events.title(item.info));
  }
  root.hidden=!list.length;
}

// Compare each projected pick with the triangles covering its pixel. Back-facing
// points and points hidden by the muzzle or the opposite cheek cannot grab input.
function occluded(i,tri){
  const p=projected, x=p[i],y=p[i+1],z=p[i+2]-1e-5;
  for(let k=0;k<tri.length;k+=3){
    const a=3*tri[k],b=3*tri[k+1],c=3*tri[k+2];
    if((p[a]<x&&p[b]<x&&p[c]<x)||(p[a]>x&&p[b]>x&&p[c]>x)||
       (p[a+1]<y&&p[b+1]<y&&p[c+1]<y)||(p[a+1]>y&&p[b+1]>y&&p[c+1]>y))continue;
    const u=p[b]-p[a],v=p[b+1]-p[a+1],r=p[c]-p[a],s=p[c+1]-p[a+1],det=u*s-v*r;
    if(Math.abs(det)<1e-14)continue;
    const dx=x-p[a],dy=y-p[a+1],t=(dx*s-dy*r)/det,w=(dy*u-dx*v)/det;
    if(t>=0&&w>=0&&t+w<=1&&p[a+2]*(1-t-w)+t*p[b+2]+w*p[c+2]<z)return true;
  }
  return false;
}

export function placePoints(cam,geometry,preview){
  camera=cam;
  if(root.hidden||!geometry.attributes.position)return;
  const w=root.clientWidth,h=root.clientHeight,pos=geometry.attributes.position.array;
  projection.multiplyMatrices(cam.projectionMatrix,cam.matrixWorldInverse);
  if(projected?.length!==pos.length)projected=new Float32Array(pos.length);
  if(!preview){
    for(let i=0;i<pos.length;i+=3)point.fromArray(pos,i).applyMatrix4(projection).toArray(projected,i);
  }
  const occupied=[];
  for(const {info,dot} of items){
    const i=3*info.vertex;
    if(preview)point.fromArray(pos,i).applyMatrix4(projection).toArray(projected,i);
    const x=(projected[i]+1)*w/2,y=(1-projected[i+1])*h/2;
    if(!preview&&dot!==drag?.dot){
      dot.hidden=x<2||x>w-2||y<2||y>h-2||occupied.some(([a,b])=>(x-a)**2+(y-b)**2<125)||
        occluded(i,geometry.index.array);
      if(!dot.hidden)occupied.push([x,y]);
    }
    if(!dot.hidden)dot.style.transform='translate('+x+'px,'+y+'px)';
  }
}

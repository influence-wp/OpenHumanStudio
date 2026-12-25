import * as T from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';

const $ = id => document.getElementById(id);
const unpack = (str, type = Uint32Array) => new type(Uint8Array.from(atob(str), c => c.charCodeAt(0)).buffer);
const vector = (x=0,y=0,z=0) => new T.Vector3(x,y,z);
const scene = new T.Scene(), camera = new T.OrthographicCamera(-1,1,1,-1,.001,60);
const renderer = new T.WebGLRenderer({canvas:$('canvas'),antialias:true,alpha:true,preserveDrawingBuffer:true});
renderer.setPixelRatio(Math.min(devicePixelRatio,2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = T.PCFSoftShadowMap;
const orbit = new OrbitControls(camera,renderer.domElement);
orbit.minZoom = .32; orbit.maxZoom = 14; orbit.zoomSpeed=.8;
scene.add(new T.HemisphereLight(0xf4f7ff,0xa9a4a0,1.0));
function light(color, power, pos) {
  const source = new T.DirectionalLight(color,power);
  source.position.set(...pos);
  scene.add(source);
  return source;
}
const key = light(0xffebd5,2.14,[-3,6,4]);
key.castShadow = true;
Object.assign(key.shadow.camera,{left:-2,right:2,top:3,bottom:-1,near:.1,far:15});
key.shadow.mapSize.set(2048,2048); key.shadow.normalBias=.0026; key.shadow.bias=-.00012;
light(0xd2e7ff,1.13,[4,2,2]);
light(0xc4dbff,2.1,[1,3,-4]);
const floor = new T.Mesh(new T.PlaneGeometry(24,24),new T.ShadowMaterial({opacity:.29}));
floor.rotation.x = -Math.PI/2; floor.position.y = -.0005; floor.receiveShadow=true; scene.add(floor);
const grid = new T.GridHelper(4,40,0x7b8490,0x626d79);
grid.material.transparent=true; grid.material.opacity=.17;
scene.add(grid);
const clay = new T.MeshStandardMaterial({roughness:.75,metalness:.02,vertexColors:true,side:T.DoubleSide});
const wireMaterial = new T.MeshBasicMaterial({transparent:true,opacity:.36,color:0x354656,wireframe:true});
const mesh = new T.Mesh(new T.BufferGeometry(),clay);
const wire = new T.Mesh(mesh.geometry,wireMaterial);
mesh.castShadow=true;mesh.receiveShadow=true;
scene.add(mesh,wire);mesh.visible=wire.visible=false;
const skeleton = new T.LineSegments(new T.BufferGeometry(),new T.LineBasicMaterial({vertexColors:true,depthTest:false,transparent:true}));
const contour = new T.Line(new T.BufferGeometry(),new T.LineBasicMaterial({color:0xffc873,depthTest:false,transparent:true}));
const marks = new T.Points(new T.BufferGeometry(),new T.PointsMaterial({color:0xffce89,size:6,sizeAttenuation:false,transparent:true,depthTest:false}));
const supports = new T.Group();
const dot = new T.Mesh(new T.SphereGeometry(1,12,8),new T.MeshBasicMaterial({color:0xf74c8c}));
skeleton.renderOrder=1;contour.renderOrder=marks.renderOrder=supports.renderOrder=2;
supports.visible=skeleton.visible=marks.visible=contour.visible=false;
scene.add(skeleton,supports,contour,marks);
let data, body, face, ids, pos, joints, colors, tab, selected, label, focus, worldSpan=2, direction='free', tip;
const color = hex => new T.Color(hex);
const boneColors=[color('#8ce6ff'),color('#ffc274'),color('#fa85b4')];
const neutral=color('#cac6be'), inactive=color('#727985'), mint=color('#61d8c0');
const point = i=>vector().fromArray(pos,3*i);
const setGeom = (obj,pts)=>{
  obj.geometry.dispose();
  obj.geometry = new T.BufferGeometry().setFromPoints(pts);
};
function draw(){
  if(supports.visible) {
    const radius=4.5*worldSpan/(camera.zoom*Math.max(1,$('stage').clientHeight));
    for(const marker of supports.children)marker.scale.setScalar(radius);
  }
  renderer.render(scene,camera);
  $('tooltip').hidden=!tip;
  if(tip){
    const p=tip.clone().project(camera), w=$('stage').clientWidth, h=$('stage').clientHeight;
    $('tooltip').style.left=Math.max(85,Math.min(w-85,(p.x+1)*w/2))+'px';
    $('tooltip').style.top=Math.max(96,Math.min(h-54,(1-p.y)*h/2))+'px';
  }
}
orbit.addEventListener('change',draw);
orbit.addEventListener('start',()=>document.querySelectorAll('[data-view]').forEach(b=>b.classList.remove('on')));
function resize(){
  const w=$('stage').clientWidth,h=$('stage').clientHeight, dx=worldSpan*w/h/2;
  renderer.setSize(w,h,false);
  Object.assign(camera,{left:-dx,right:dx,top:worldSpan/2,bottom:-worldSpan/2});
  camera.updateProjectionMatrix();
  draw();
}
new ResizeObserver(resize).observe($('stage'));
export function frame(which=focus,view=direction){
  if (!pos) return;
  focus=which;direction=view;
  const head=which==='head', animal=data.kind!=='humanoid';
  const box=new T.Box3();
  if(head) {
    for(const r of face) if(r.name!=='cranium') for(let k=0;k<r.ids.length;k++) if(r.w[k]>.15)box.expandByPoint(point(r.ids[k]));
    if(box.isEmpty())for(const i of ids)box.expandByPoint(point(i));
  }else box.setFromBufferAttribute(mesh.geometry.getAttribute('position'));
  const aim=box.getCenter(vector());
  const eye=({front:vector(0,0,1),side:vector(1,0,0),back:vector(0,0,-1),
    free:animal ? (head?vector(.77,.15,1):vector(1,.22,.58)) : vector(.37,head ? .06:.13,1)})[view].normalize();
  const span=box.getSize(vector());
  const w=$('stage').clientWidth,h=$('stage').clientHeight;
  const right=vector(eye.z,0,-eye.x).normalize(),up=eye.clone().cross(right);
  const spanOn=d=>Math.abs(d.x)*span.x+Math.abs(d.y)*span.y+Math.abs(d.z)*span.z;
  worldSpan=Math.max(spanOn(right)*h/w*1.13,spanOn(up)*Math.max(head?1.12:1.16,h/Math.max(h-142,h*.60)));
  camera.zoom=1;
  camera.position.copy(eye.multiplyScalar(worldSpan*2+4).add(aim));
  orbit.target.copy(aim);orbit.update();
  $('head').classList.toggle('on',head);$('fit').classList.toggle('on',!head);
  document.querySelectorAll('[data-view]').forEach(b=>b.classList.toggle('on',b.dataset.view===view));
  resize();
  if(skeleton.visible)paint();
}
function unpackRegion(r, map){
  const idx=unpack(r.ids);
  return {...r,ids:map?idx.map(i=>map[i]):idx,w:unpack(r.w,Float32Array)};
}
export function install(topology){
  data=topology;ids=unpack(data.head);
  body=data.body.map(r=>unpackRegion(r));face=data.face.map(r=>unpackRegion(r,ids));
  mesh.geometry.dispose();
  mesh.geometry=new T.BufferGeometry();
  mesh.geometry.setIndex(new T.BufferAttribute(unpack(data.faces),1));
  wire.geometry=mesh.geometry;
  pos=null;tip=null;direction='free';
  mesh.visible=wire.visible=supports.visible=skeleton.visible=marks.visible=contour.visible=false;
}
export function update(packet){
  pos=packet.vertices; joints=packet.joints;
  colors=new Float32Array(pos.length);
  mesh.geometry.setAttribute('position',new T.BufferAttribute(pos,3));
  mesh.geometry.setAttribute('color',new T.BufferAttribute(colors,3));
  mesh.geometry.computeBoundingSphere();mesh.geometry.computeVertexNormals();mesh.visible=true;
  paint();
}
function line(spec){
  const pts=spec.triangles.length ? spec.triangles.map(([indices,ws])=>indices.reduce((p,i,k)=>p.addScaledVector(point(i),ws[k]),vector()))
    : spec.edges.length ? spec.edges.map(([i,j,w])=>point(j).lerp(point(i),w)) : spec.ids.map(point);
  if(!pts.length || spec.kind==='semantic')return;
  if(spec.kind==='circumference')pts.push(pts[0]);
  if(spec.kind==='axis' && pts.length===2) {
    const [a,b]=pts,c=a.clone(),d=b.clone();
    c.x=d.x=mesh.geometry.boundingSphere.center.x+mesh.geometry.boundingSphere.radius*.78;
    c.z=d.z=b.z;
    pts.splice(1,0,c,d);
  }
  setGeom(contour,pts);contour.visible=true;
  tip=pts[Math.floor(pts.length/2)].clone();
  $('tooltip').textContent=label;
}
function palette(){
  for(let i=0;i<pos.length/3;i++)neutral.toArray(colors,3*i);
  for (const sphere of data.spheres){
    const center=sphere.reduce((p,i)=>p.add(point(i)),vector()).divideScalar(sphere.length);
    for(const i of sphere){
      const normal=point(i).sub(center).normalize();
      color(normal.z>.975?'#34312b':normal.z>.89?'#837256':'#dbd6d0').toArray(colors,3*i);
    }
  }
  for(const rows of data.surfaces) rows.forEach((row,y)=>row.forEach((i,x)=>{
    let d=Math.hypot(.68*(x-(row.length-1)/2),y-(rows.length-1)/2);
    color(d<2?'#241e1c':d<3.6?'#795339':'#43302b').toArray(colors,3*i);
  }));
  if($('weights').classList.contains('on')){
    const groups=tab==='face'?face:body;
    const fields=groups.filter(r=>r.name===selected || ($('mirror').checked && r.peer===selected));
    const heat = fields.length>0;
    const m=new Float32Array(colors.length);
    if(heat) for(let i=0;i<pos.length/3;i++)inactive.toArray(colors,3*i);
    for(const [k,r] of (heat ? fields : groups).entries()){
      const col=heat ? mint : new T.Color().setHSL((k*.618+.31)%1,.51,.53);
      const delta=col.clone().sub(heat?inactive:neutral).toArray();
      for(let j=0;j<r.ids.length;j++) {
        const i=r.ids[j]*3,w=r.w[j];
        for(let d=0;d<3;d++)m[i+d]+=w*delta[d];
      }
    }
    for(let i=0;i<colors.length;i++)colors[i]+=m[i];
  }
  mesh.geometry.getAttribute('color').needsUpdate=true;
}
function paint(){
  if(!pos)return;
  palette();
  tip=null;contour.visible=false;marks.visible=false;
  wire.visible=$('wire').classList.contains('on');
  skeleton.visible=$('bones').classList.contains('on');
  $('legend').hidden=!skeleton.visible;
  supports.visible=skeleton.visible;
  if(skeleton.visible) {
    const lines=[],rgb=[],present=[0,0,0];
    supports.clear();
    data.parents.forEach((parent,i)=>{
      if(focus==='head' && !data.headJoints.includes(i))return;
      const type=data.core.includes(i)?0:data.dependent.includes(i)?1:2;
      present[type]++;
      const end=vector().fromArray(joints,i*3);
      // Depth-tested markers keep the opposite side and parent links off the face.
      if(type===2){
        const marker=dot.clone();
        marker.position.copy(end);
        supports.add(marker);
        return;
      }
      if(parent<0 || (focus==='head' && !data.headJoints.includes(parent)))return;
      lines.push(vector().fromArray(joints,parent*3),end);
      const col=boneColors[type];
      rgb.push(...col.toArray(),...col.toArray());
    });
    setGeom(skeleton,lines);
    skeleton.geometry.setAttribute('color',new T.Float32BufferAttribute(rgb,3));
    $('legend').replaceChildren();
    ['核心骨','依赖骨','贴表骨'].forEach((s,i)=>{
      if(!present[i])return;
      const b=document.createElement('b'); b.style.color='#'+boneColors[i].getHexString();
      b.textContent=s+' '+present[i];$('legend').append(b);
    });
  }
  if(tab==='measure'){
    const spec=data.measures.find(m=>m.name===selected);
    if(spec)line(spec);
  }else if(tab==='face' && selected in data.poles){
    const r=face.find(r=>r.name===selected);
    const anchors=[point(ids[data.poles[selected]])];
    if($('mirror').checked && r.peer in data.poles)anchors.push(point(ids[data.poles[r.peer]]));
    setGeom(marks,anchors);marks.visible=true;
  }
  draw();
}
export function inspect(mode,name,text){
  tab=mode;selected=name;label=text;paint();
}
for(const k of ['wire','weights','bones']) $(k).onclick=()=>{$(k).classList.toggle('on');paint()};
$('fit').onclick=()=>frame('body');$('head').onclick=()=>frame('head');
document.querySelectorAll('[data-view]').forEach(b=>b.onclick=()=>frame(focus,b.dataset.view));
export function onPick(select){
  const raycaster=new T.Raycaster();
  let start;
  $('canvas').addEventListener('pointerdown',ev=>{start=[ev.clientX,ev.clientY]});
  $('canvas').addEventListener('click',ev=>{
    if(!pos||!start||Math.hypot(ev.clientX-start[0],ev.clientY-start[1])>4)return;
    const b=$('canvas').getBoundingClientRect();
    raycaster.setFromCamera(new T.Vector2(2*(ev.clientX-b.left)/b.width-1,1-2*(ev.clientY-b.top)/b.height),camera);
    const hit=raycaster.intersectObject(mesh)[0]; if(!hit)return;
    let best=0, picked;
    const target=tab==='face'?face:body;
    for(const r of target){
      const k=r.ids.indexOf(hit.face.a);
      if(k!==-1 && r.w[k]>best){picked=r.name;best=r.w[k]}
    }
    if(picked)select(tab==='face'?'face':'body',picked);
  });
}
export function saveOBJ(name){
  if(!pos)return;
  const rows=['# MetaCha neutral, metres','o '+name],tri=mesh.geometry.index.array;
  for(let i=0;i<pos.length;i+=3)rows.push('v '+pos[i]+' '+pos[i+1]+' '+pos[i+2]);
  for(let i=0;i<tri.length;i+=3)rows.push('f '+(tri[i]+1)+' '+(tri[i+1]+1)+' '+(tri[i+2]+1));
  const a=document.createElement('a');
  a.download=name+'.obj';a.href=URL.createObjectURL(new Blob([rows.join('\n')],{type:'text/plain'}));a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),1000);
}

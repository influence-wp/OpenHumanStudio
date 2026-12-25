import * as T from 'three';

const textures=new Map();
const manager=new T.LoadingManager();
const canvas=document.getElementById('canvas');
manager.onStart=()=>{canvas.dataset.textures='loading'};
let drawLoaded;
manager.onLoad=()=>{canvas.dataset.textures='ready';drawLoaded?.()};
manager.onError=()=>{document.getElementById('note').textContent='部分材质贴图加载失败，请检查资产文件。'};
const loader=new T.TextureLoader(manager);
export function texture(name,redraw){
  drawLoaded=redraw;
  if(!textures.has(name)){
    const mask=name.startsWith('mpfb_');
    const map=loader.load('/static/materials/'+name+(mask?'.jpg':'.png'));
    if(!mask&&name!=='sss'&&!name.endsWith('_normal'))map.colorSpace=T.SRGBColorSpace;
    map.anisotropy=4;
    textures.set(name,map);
  }
  return textures.get(name);
}
export function decode(text,Type=Float32Array){
  if(Uint8Array.fromBase64)return new Type(Uint8Array.fromBase64(text).buffer);
  const bytes=atob(text),buf=new Uint8Array(bytes.length);
  for(let i=0;i<bytes.length;i++)buf[i]=bytes.charCodeAt(i);
  return new Type(buf.buffer);
}

// The source mesh keeps its original indices, including shared normals at UV seams.
// Only the draw mesh splits vertices. Picking, measurements and OBJ use the source.
export function chart(source,uv){
  const geometry=new T.BufferGeometry(),order=source.index.array;
  const index=new Uint32Array(order.length),table=new Map(),vertices=[],coords=[];
  for(let i=0;i<order.length;i++){
    const id=order[i],u=uv[2*i],v=uv[2*i+1],key=id+' '+u+' '+v;
    let copy=table.get(key);
    if(copy===undefined){
      copy=vertices.length;table.set(key,copy);
      vertices.push(id);coords.push(u,v);
    }
    index[i]=copy;
  }
  geometry.setIndex(new T.BufferAttribute(index,1));
  geometry.setAttribute('uv',new T.Float32BufferAttribute(coords,2));
  const ids=Uint32Array.from(vertices),versions={};
  geometry.userData.sync=()=>{
    for(const [key,attr] of Object.entries(source.attributes)){
      if(versions[key]===attr.version)continue;
      const n=attr.itemSize;
      if(!geometry.attributes[key])
        geometry.setAttribute(key,new T.BufferAttribute(new Float32Array(ids.length*n),n));
      const dst=geometry.attributes[key],out=dst.array,src=attr.array;
      for(let i=0;i<ids.length;i++)for(let j=0;j<n;j++)out[i*n+j]=src[ids[i]*n+j];
      dst.needsUpdate=true;
      versions[key]=attr.version;
    }
    geometry.boundingSphere=source.boundingSphere;
  };
  geometry.userData.sync();
  return geometry;
}

// Insert tangent-projected midpoints for the shaded view. The input positions
// and vertex IDs remain authoritative for hit testing, fitting and export.
function rounded(display){
  const corners=display.index.array,n=display.attributes.position.count;
  const edges=new Map(),ends=[];
  function midpoint(i,j){
    const key=Math.min(i,j)*n+Math.max(i,j);
    if(!edges.has(key)){edges.set(key,n+ends.length/2);ends.push(i,j)}
    return edges.get(key);
  }
  const triangles=new Uint32Array(corners.length*4);
  for(let i=0;i<corners.length;i+=3){
    const a=corners[i],b=corners[i+1],c=corners[i+2];
    const d=midpoint(a,b),e=midpoint(b,c),f=midpoint(c,a);
    triangles.set([a,d,f, d,b,e, f,e,c, d,e,f],4*i);
  }
  const out=new T.BufferGeometry(),pairs=Uint32Array.from(ends);
  out.setIndex(new T.BufferAttribute(triangles,1));
  const versions={};
  out.userData.sync=()=>{
    display.userData.sync?.();
    const project=versions.position!==display.attributes.position.version;
    for(const [key,attr] of Object.entries(display.attributes)){
      if(versions[key]===attr.version)continue;
      const k=attr.itemSize;
      if(!out.attributes[key])out.setAttribute(key,new T.BufferAttribute(new Float32Array((n+pairs.length/2)*k),k));
      const dst=out.attributes[key],v=dst.array;
      v.set(attr.array);
      let p=n*k;
      for(let i=0;i<pairs.length;i+=2){
        const a=pairs[i]*k,b=pairs[i+1]*k;
        for(let j=0;j<k;j++)v[p++]=.5*(v[a+j]+v[b+j]);
      }
      versions[key]=attr.version;
      dst.needsUpdate=true;
    }
    if(!project)return;
    const xyz=out.attributes.position.array,m=out.attributes.normal.array;
    for(let i=0,p=3*n;i<pairs.length;i+=2,p+=3){
      const a=pairs[i]*3,b=pairs[i+1]*3;
      const dx=xyz[b]-xyz[a],dy=xyz[b+1]-xyz[a+1],dz=xyz[b+2]-xyz[a+2];
      if(m[a]*m[b]+m[a+1]*m[b+1]+m[a+2]*m[b+2]<.42)continue;
      const da=dx*m[a]+dy*m[a+1]+dz*m[a+2],db=dx*m[b]+dy*m[b+1]+dz*m[b+2];
      for(let j=0;j<3;j++)xyz[p+j]+=.125*(m[b+j]*db-m[a+j]*da);
    }
    out.boundingSphere=display.boundingSphere;
  };
  return out;
}

export function smoothDisplay(source,surface){
  return rounded(surface?chart(source,decode(surface.uv)):source);
}

export function hairCards(maps,redraw){
  if(!maps)return;
  const group=new T.Group();
  function create(name){
    const geometry=new T.BufferGeometry(),index=decode(maps[name+'_faces'],Uint16Array);
    const ids=decode(maps[name+'_ids'],Uint16Array),w=decode(maps[name+'_w']);
    const offset=decode(maps[name+'_offset']),n=ids.length/(offset.length/3);
    geometry.setIndex(new T.BufferAttribute(index,1));
    const pos=new T.BufferAttribute(offset.slice(),3);
    geometry.setAttribute('position',pos);
    const lashes=name==='lash';
    const mat=lashes?new T.MeshBasicMaterial({map:texture('lashes',redraw),side:T.DoubleSide,
      transparent:true,alphaTest:.03,opacity:.85,depthWrite:false,color:0x704e43}):
      new T.MeshPhysicalMaterial({map:texture(name,redraw),side:T.DoubleSide,alphaTest:.42,alphaToCoverage:true,
        normalMap:name==='short02'?texture('short02_normal',redraw):null,normalScale:new T.Vector2(.64,.64),
        anisotropy:.72,anisotropyRotation:Math.PI/2,specularIntensity:.44});
    const card=new T.Mesh(chart(geometry,decode(maps[name+'_uv'])),mat);
    card.frustumCulled=false;
    card.userData.fit=(points,scale,rotation)=>{
      for(let i=0;i<offset.length;i++)pos.array[i]=offset[i]*scale;
      if(rotation)pos.applyMatrix3(rotation);
      for(let i=0;i<ids.length;i++){
        const dst=Math.floor(i/n)*3,src=ids[i]*3;
        for(let j=0;j<3;j++)pos.array[dst+j]+=w[i]*points[src+j];
      }
      pos.needsUpdate=true;
      if(!lashes)geometry.computeVertexNormals();
      card.geometry.userData.sync();
    };
    group.add(card);
    return card;
  }
  const lash=create('lash');
  let active;
  group.userData.refresh=(style,points,scale,dirty,rotation)=>{
    const selected=['','short02','bob02'][style.hair?.style||0];
    if(active?.name!==selected){
      if(active){
        group.remove(active);active.material.dispose();active.geometry.dispose();active=null;
      }
      if(selected){active=create(selected);active.name=selected;dirty=true}
    }
    if(dirty)lash.userData.fit(points,scale,rotation);
    if(active){
      if(dirty)active.userData.fit(points,scale,rotation);
      active.material.color.set(style.hair.color).multiplyScalar(selected==='short02'?13:2.25);
      active.material.roughness=style.hair.roughness;
    }
  };
  return group;
}

// Apply the identity field to the final crown positions, before any preview motion.
function fitMouth(xyz,grid,field){
  const {shape,origin,step}=grid,sy=shape[2]*3,sx=shape[1]*sy;
  const t=[0,0,0];
  for(let i=0;i<xyz.length;i+=3){
    for(let j=0;j<3;j++)t[j]=Math.max(0,Math.min(shape[j]-1,(xyz[i+j]-origin[j])/step[j]));
    const x=Math.min(shape[0]-2,Math.floor(t[0])),y=Math.min(shape[1]-2,Math.floor(t[1]));
    const z=Math.min(shape[2]-2,Math.floor(t[2])),dx=t[0]-x,dy=t[1]-y,dz=t[2]-z;
    for(let k=0;k<3;k++){
      const p=x*sx+y*sy+z*3+k;
      const x0=(field[p]*(1-dz)+field[p+3]*dz)*(1-dy)+(field[p+sy]*(1-dz)+field[p+sy+3]*dz)*dy;
      const q=p+sx;
      const x1=(field[q]*(1-dz)+field[q+3]*dz)*(1-dy)+(field[q+sy]*(1-dz)+field[q+sy+3]*dz)*dy;
      xyz[i+k]+=x0*(1-dx)+x1*dx;
    }
  }
}

export function buildTeeth(asset,redraw){
  const group=new T.Group();
  if(!asset?.vertices)return group;
  const base=decode(asset.vertices),tags=decode(asset.tags);
  const g=new T.BufferGeometry(),pos=new T.BufferAttribute(base.slice(),3);
  g.setAttribute('position',pos);
  g.setIndex(new T.BufferAttribute(decode(asset.faces,Uint16Array),1));
  g.setAttribute('dental',new T.BufferAttribute(tags,4));
  const enamel=new T.MeshPhysicalMaterial({side:T.DoubleSide,clearcoat:.23,clearcoatRoughness:.22});
  const tint=new T.Color(),gum=new T.Color(),map=texture('enamel',redraw);
  enamel.onBeforeCompile=shader=>{
    shader.uniforms.toothMap={value:map};
    shader.uniforms.toothColor={value:tint};
    shader.uniforms.gumColor={value:gum};
    shader.vertexShader='attribute vec4 dental; varying vec4 archSample;\n'+shader.vertexShader
      .replace('#include <begin_vertex>','#include <begin_vertex>\narchSample=vec4(uv,dental.yz);');
    shader.fragmentShader='uniform sampler2D toothMap; uniform vec3 toothColor,gumColor; varying vec4 archSample;\n'+shader.fragmentShader
      .replace('#include <color_fragment>',`
        vec3 baked=texture2D(toothMap,archSample.xy).rgb;
        float tip=archSample.z,tissue=archSample.w;
        vec3 ivory=mix(toothColor*vec3(.91,.83,.72),toothColor,tip)*(.40+1.08*baked);
        ivory=mix(ivory,vec3(.59,.68,.72),.18*smoothstep(.77,.98,tip));
        diffuseColor.rgb=mix(ivory,gumColor*vec3(.42+2.1*baked.r,.42+3.9*baked.g,.46+3.8*baked.b),tissue);
      `)
      .replace('#include <roughnessmap_fragment>',`#include <roughnessmap_fragment>
        roughnessFactor=mix(roughnessFactor,.45,tissue);`);
  };
  const part=new T.Mesh(chart(g,decode(asset.uv)),enamel);
  part.castShadow=part.receiveShadow=true;
  group.add(part);
  const deltas=Object.entries(asset.deltas).map(([k,d])=>[k,decode(d)]);
  let previous;
  group.userData.apply=(style,gap,{clearance,field})=>{
    tint.set(style.enamel.color);gum.set(style.enamel.gum);
    enamel.roughness=.58-.39*style.enamel.gloss;
    const params={...style.crown,...style.bite,gap,clearance,field};
    if(previous&&Object.keys(params).every(k=>previous[k]===params[k]))return false;
    previous=params;
    params.product=params.tooth_spacing*params.narrowness;
    const xyz=pos.array;
    xyz.set(base);
    for(const [key,d] of deltas){
      const strength=params[key];
      if(strength)for(let j=0;j<xyz.length;j++)xyz[j]+=strength*d[j];
    }
    if(clearance)for(let i=0;i<pos.count;i++)
      xyz[3*i+1]+=(.5-tags[i*4])*(1-tags[i*4+2])*clearance;
    if(field)fitMouth(xyz,asset.grid,decode(field));
    // Inspection gap rotates the mandible about the posterior hinge, in the viewer only.
    for(let i=0;gap&&i<pos.count;i++){
      const angle=tags[i*4]*Math.atan(gap/.067),c=Math.cos(angle),s=Math.sin(angle);
      const y=xyz[3*i+1]-1.46,z=xyz[3*i+2]-.072;
      xyz[3*i+1]=1.46+c*y-s*z;xyz[3*i+2]=.072+c*z+s*y;
    }
    pos.needsUpdate=true;g.computeVertexNormals();g.computeBoundingSphere();
    part.geometry.userData.sync();
    return true;
  };
  const tongueIds=decode(asset.tongue,Uint16Array);
  const tg=new T.BufferGeometry(),tp=new T.BufferAttribute(new Float32Array(tongueIds.length*3),3);
  tg.setAttribute('position',tp);
  tg.setIndex(new T.BufferAttribute(decode(asset.tongueFaces,Uint16Array),1));
  const tongue=new T.Mesh(tg,new T.MeshPhysicalMaterial({color:0xb26066,roughness:.39,clearcoat:.16}));
  tongue.visible=false;group.add(tongue);
  group.userData.fitTongue=(points,frame,gap,display)=>{
    tongue.visible=display;
    if(!display)return;
    const angle=Math.atan(gap/.067),c=Math.cos(angle),s=Math.sin(angle);
    for(let i=0;i<tongueIds.length;i++){
      const idx=tongueIds[i]*3;
      const x=(points[idx]-frame.origin[0])/frame.scale[0];
      const y=(points[idx+1]-frame.origin[1])/frame.scale[1]-1.46;
      const z=(points[idx+2]-frame.origin[2])/frame.scale[2]-.072;
      tp.setXYZ(i,x,1.46+c*y-s*z,.072+c*z+s*y);
    }
    tp.needsUpdate=true;tg.computeVertexNormals();tg.computeBoundingSphere();
  };
  group.userData.pose=(points,oral)=>{
    previous=null;
    group.position.set(0,0,0);group.scale.setScalar(1);
    pos.array.set(oral);pos.needsUpdate=true;
    g.computeVertexNormals();g.computeBoundingSphere();part.geometry.userData.sync();
    group.userData.fitTongue(points,{origin:[0,0,0],scale:[1,1,1]},0,true);
  };
  group.userData.source=g;
  return group;
}

export function updateTeeth(group,style,frame,gap){
  if(!frame||!group.children.length)return;
  group.position.fromArray(frame.origin);group.scale.fromArray(frame.scale);
  return group.userData.apply(style,gap,frame);
}

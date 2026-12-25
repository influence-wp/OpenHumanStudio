import * as T from 'three';
import {texture,decode} from './metacha-surface.js';

const uniforms={
  irisPair:{value:[new T.Color(),new T.Color()]},innerPair:{value:[new T.Color(),new T.Color()]},
  scleraPair:{value:[new T.Color(),new T.Color()]},
  irisShape:{value:[new T.Vector4(),new T.Vector4()]},irisLight:{value:[new T.Vector4(),new T.Vector4()]},
  skinParams:{value:new T.Vector4()},useLook:{value:0},coatParams:{value:new T.Vector4()},coatTint:{value:new T.Color()},
  skinMap:{value:null},secondMap:{value:null},complexion:{value:.2},irisMap:{value:null},browMap:{value:null},mode:{value:0},lipTint:{value:new T.Color()},lipControl:{value:new T.Vector3()},
  scatterMap:{value:null},lipMap:{value:null},lidMap:{value:null},oralMap:{value:null},
  browTint:{value:new T.Color()},browControl:{value:new T.Vector4()},browOrigin:{value:new T.Vector4()},
};
const shaderCode=`
varying vec4 vStudioEye;
varying vec2 vMucosa;
varying vec3 vBind;
varying vec2 vChart;
uniform float useLook,mode;
uniform vec4 coatParams,skinParams,browControl,browOrigin;
uniform vec3 coatTint,lipTint,browTint,lipControl;
uniform sampler2D scatterMap,lipMap,lidMap,oralMap;
uniform float complexion;
uniform sampler2D skinMap,secondMap,irisMap,browMap;
float coatHash(vec3 p){
  p=fract(p*vec3(.1031,.103,.0973));
  p+=dot(p,p.yxz+33.33);
  return fract((p.x+p.y)*p.z);
}
float coatNoise(vec3 p){
  vec3 c=floor(p),d=fract(p);
  d=d*d*(3.-2.*d);
  vec3 k=vec3(1.,0.,0.);
  return mix(mix(mix(coatHash(c),coatHash(c+k.xyy),d.x),mix(coatHash(c+k.yxy),coatHash(c+k.xxy),d.x),d.y),
             mix(mix(coatHash(c+k.yyx),coatHash(c+k.xyx),d.x),mix(coatHash(c+k.yxx),coatHash(c+1.),d.x),d.y),d.z);
}
vec3 coatSurface(vec3 base){
  vec3 p=vBind*(5.+17.*(1.-coatParams.y));
  p.x=abs(p.x);
  float warp=coatNoise(p*.63),flecks=coatNoise(p*4.6);
  float spots=coatNoise(p+vec3(1.3*warp,0.,warp));
  float bands=.5+.5*cos(p.z*3.+p.y*.87+6.*warp+1.9*coatNoise(p*1.43));
  float mask=mix(spots,bands,coatParams.z)+.18*(flecks-.5);
  float edge=smoothstep(.545,.71,mask);
  float belly=1.-smoothstep(.22,1.,vBind.y);
  return mix(base,coatTint,edge*coatParams.x)*(1.+.48*belly*coatParams.w);
}
uniform vec3 irisPair[2],innerPair[2],scleraPair[2];
uniform vec4 irisShape[2],irisLight[2];

vec3 eyeSurface(vec2 p,int side){
  vec4 shape=irisShape[side],detail=irisLight[side];
  vec2 q=p/shape.x;
  float r=length(q),aa=clamp(fwidth(r),.004,.085);
  vec2 dir=q/max(.0001,r);
  vec2 center=vec2(.704,.703);
  float pupil=length(q*vec2(1.+detail.z*3.5,1.-detail.z*.5));
  float radial=mix(.318,.99,clamp((r-shape.y)/(1.-shape.y),0.,1.));
  vec3 fiber=texture2D(irisMap,center+dir*radial*.113).rgb;
  float detailMask=smoothstep(.13,.45,r)*(1.-smoothstep(.8,1.15,r));
  float rays=dot(fiber,vec3(.23,.49,.28));
  vec3 iris=mix(irisPair[side],innerPair[side],1.-smoothstep(.19,shape.w+.33,r+.19*rays));
  iris*=max(.14,1.+detail.x*detailMask*(rays-.35)*4.3);
  iris*=1.-shape.z*smoothstep(.77,.97,r);
  iris=mix(vec3(.002,.0016,.002),iris,smoothstep(shape.y-aa,shape.y+aa,pupil));
  vec3 whiteTex=texture2D(irisMap,center+dir*(.125+.141*smoothstep(1.,2.2,r))).rgb;
  vec3 white=scleraPair[side]*mix(vec3(.88),whiteTex*1.86,detail.w);
  white*=1.-.41*smoothstep(.35,.98,length(p));
  float shade=1.-.53*smoothstep(.01,.42,p.y);
  return mix(white,iris,1.-smoothstep(.96-aa,1.+aa,r))*shade;
}
float skinHeight(vec3 p){
  float blur=length(fwidth(p));
  float coarse=coatNoise(p*405.);
  float pores=coatNoise(p*1480.);
  return .42*coarse*(1.-smoothstep(.0015,.004,blur))+
    (pores-.6*smoothstep(.59,.9,pores))*(1.-smoothstep(.0004,.0016,blur));
}
vec3 hairline(vec3 base){
  float t=(abs(vBind.x)-browOrigin.x)/browOrigin.z;
  float dy=(vBind.y-browOrigin.y)/browOrigin.z - browOrigin.w*t - browControl.z*.18;
  vec2 uv=vec2(.038+.897*t,.60+(dy-.066)*.47/max(.13,browControl.y));
  if(uv.x<0.||uv.x>1.||uv.y<.46||uv.y>.77||vBind.z<browControl.w)return base;
  float density=texture2D(browMap,uv).a;
  return mix(base,browTint,browControl.x*smoothstep(.03,.71,density));
}
// Screen derivatives of a height field in rest space, independent of UV seams.
vec3 microNormal(vec3 n,vec3 viewPos,float height){
  vec3 vx=dFdx(viewPos),vy=dFdy(viewPos);
  vec3 cx=cross(vy,n),cy=cross(n,vx);
  float det=dot(vx,cx);
  vec3 grad=cx*dFdx(height)+cy*dFdy(height);
  return normalize(n-sign(det)*grad/max(abs(det),1.e-14));
}`;

export function bindMaterial(material){
  material.onBeforeCompile=shader=>{
    Object.assign(shader.uniforms,uniforms);
    shader.vertexShader='attribute vec2 studioMouth; varying vec2 vMucosa; attribute vec4 studioEye; attribute vec3 studioBind; varying vec4 vStudioEye; varying vec3 vBind; varying vec2 vChart;\n'+
      shader.vertexShader.replace('#include <begin_vertex>','#include <begin_vertex>\nvStudioEye=studioEye; vMucosa=studioMouth; vBind=studioBind; vChart=uv;');
    shader.fragmentShader=shaderCode+'\n'+shader.fragmentShader
      .replace('#include <color_fragment>',`#include <color_fragment>
        float eyeMask=smoothstep(.54,.95,abs(vStudioEye.z))*useLook;
        int eyeSide=vStudioEye.z<0.?1:0;
        float skin=useLook*(1.-eyeMask);
        float lip=0.,heightField=0.,fabric=0.,tone=0.,sss=1.,wet=0.;
        if(eyeMask>0.){
          diffuseColor.rgb=mix(diffuseColor.rgb,eyeSurface(vStudioEye.xy,eyeSide),eyeMask);
        }else if(useLook>.5){
          if(mode>1.5){
            diffuseColor.rgb=coatSurface(diffuseColor.rgb);
            vec3 fur=vBind*vec3(715.,700.,165.);
            float fibers=coatNoise(fur+coatNoise(fur*.18)*1.4)-.5;
            float fade=1.-smoothstep(.001,.005,length(fwidth(vBind)));
            diffuseColor.rgb*=1.+fibers*.55*skinParams.x*fade;
            heightField=skinParams.x*fibers*.0005*fade;
          }else if(mode>.5){
            vec3 albedo=mix(texture2D(skinMap,vChart).rgb,texture2D(secondMap,vChart).rgb,complexion);
            float luma=dot(albedo,vec3(.25,.62,.13));
            float neckline=1.337+.026*smoothstep(.011,.081,abs(vBind.x))-.065*(vBind.z-.044);
            vec3 arm=vec3(abs(vBind.x),vBind.yz)-vec3(.430,.998,.158);
            float cuff=max(.29-abs(vBind.x),-dot(arm,vec3(.51,-.50,.70)));
            float edge=min(min(neckline-vBind.y,vBind.y-.107),cuff);
            fabric=smoothstep(-.0006,.0006,edge);
            vec3 tint=albedo/vec3(.66,.34,.235);
            float mask=texture2D(lipMap,vChart).r;
            float border=.06+.43*lipControl.z;
            lip=smoothstep(.5-border,.5+border,mask);
            wet=max(lip,texture2D(lidMap,vChart).r*.76);
            sss=clamp((texture2D(scatterMap,vChart).r-.25)*9.,.18,1.4);
            vec3 base=diffuseColor.rgb*mix(tint,vec3(1.),.06+.38*lip);
            float tongue=vMucosa.y;
            float mucosa=max(texture2D(oralMap,vChart).r,smoothstep(.17,.9,vMucosa.x));
            base=mix(base,lipTint*(.52+1.3*luma),lip*lipControl.x);
            base=mix(base,vec3(.074,.009,.011),mucosa);
            base=mix(base,vec3(.285,.062,.072)*(.63+.42*luma),tongue);
            wet=max(wet,.74*max(mucosa,tongue));
            vec3 cloth=mix(vec3(.047,.064,.083),vec3(.085,.112,.137),1.-smoothstep(.006,.007,edge));
            diffuseColor.rgb=mix(hairline(base),cloth,fabric);
            skin*=1.-fabric;
            float pore=skinHeight(vBind);
            heightField=skinParams.x*(.000093*pore+.00029*luma)*(1.-fabric);
            tone=skinParams.x*(pore-.53);
            diffuseColor.rgb*=1.+.105*tone*skin;
          }
        }`)
      .replace('#include <roughnessmap_fragment>',`#include <roughnessmap_fragment>
        roughnessFactor=mix(roughnessFactor,vStudioEye.w,useLook);
        roughnessFactor=mix(roughnessFactor,.53-.34*lipControl.y,lip);
        roughnessFactor=mix(clamp(roughnessFactor-.052*wet+.14*tone,.17,1.),.82,fabric);
        roughnessFactor=mix(roughnessFactor,.34-.265*irisLight[eyeSide].y,eyeMask);`)
      .replace('#include <normal_fragment_maps>',`#include <normal_fragment_maps>
        vec3 detailNormal=microNormal(normal,-vViewPosition,heightField);
        normal=mix(normal,detailNormal,skin);
        if(eyeMask>.5&&mode<1.5){
          vec2 xy=vStudioEye.xy;
          vec3 cornea=normalize(mat3(viewMatrix)*vec3(xy,sqrt(max(.0001,1.-dot(xy,xy)))));
          normal=normalize(mix(normal,cornea,.78));
        }`)
      .replace('#include <lights_physical_fragment>',`#include <lights_physical_fragment>
        material.specularColor*=mix(1.,skinParams.y*1.48+.39*wet,skin);
        material.specularColor*=mix(1.,.37+irisLight[eyeSide].y,eyeMask);`)
      .replace('#include <opaque_fragment>',`
        if(eyeMask>0.){
          vec3 reflection=inverseTransformDirection(reflect(-geometryViewDir,normal),viewMatrix);
          vec2 softbox=abs(reflection.xy-vec2(-.39,.32));
          float glint=1.-smoothstep(.76,1.18,length(softbox*vec2(7.9,10.1)));
          glint+=.38*(1.-smoothstep(.05,.09,length(reflection.xy-vec2(.54,.2))));
          outgoingLight+=glint*eyeMask*smoothstep(0.,.42,reflection.z)*irisLight[eyeSide].y*vec3(1.9,2.,2.1);
        }
        // A short-range diffuse wrap approximates the RGB skin response in a single pass.
        if(skin>.0){
          float rim=pow(1.-max(0.,dot(geometryViewDir,normal)),3.);
          vec3 scatter=vec3(0.);
          #if NUM_DIR_LIGHTS > 0
            for(int k=0;k<NUM_DIR_LIGHTS;k++){
              float ndl=dot(normal,directionalLights[k].direction);
              vec3 width=vec3(.38,.17,.095);
              scatter+=directionalLights[k].color*(max(vec3(0.),(ndl+width)/(1.+width))-max(ndl,0.));
            }
          #endif
          outgoingLight+=skin*sss*skinParams.z*diffuseColor.rgb*scatter*.31;
          outgoingLight+=skin*skinParams.w*rim*(.16+.42*sqrt(diffuseColor.rgb));
        }
        if(useLook>.5){
          float depth=smoothstep(.082,.141,vBind.z);
          outgoingLight*=mix(1.,.14+.31*depth,smoothstep(.08,.96,vMucosa.x));
          outgoingLight*=mix(1.,.21+.50*depth,vMucosa.y);
        }
        #include <opaque_fragment>`);
  };
}
const clamp=x=>Math.min(1,Math.max(0,x));
const sq=x=>x*x;
function smooth(a,b,x){
  const t=clamp((x-a)/(b-a));
  return t*t*(3-2*t);
}
function at(array,i){return new T.Vector3().fromArray(array,i*3)}
export function settings(data,overrides){
  const groups={};
  for(const sections of Object.values(data.appearance||{})){
    for(const [group,fields] of Object.entries(sections)){
      const values=groups[group]={};
      for(const [name,spec] of Object.entries(fields))values[name]=overrides[group+'/'+name]??spec.default;
    }
  }
  return groups;
}

function setEyeCoords(data,pos,attr){
  for(const ids of data.spheres){
    const c=ids.reduce((p,i)=>p.add(at(pos,i)),new T.Vector3()).divideScalar(ids.length);
    for(const i of ids){
      const n=at(pos,i).sub(c).normalize();
      attr.setXYZ(i,n.x,n.y,n.z>-.1?Math.sign(c.x):0);
    }
  }
  for(const rows of data.surfaces){
    const mid=rows[(rows.length-1)/2];
    const side=Math.sign(pos[mid[(mid.length-1)/2]*3]);
    rows.forEach((row,r)=>row.forEach((i,c)=>{
      const x=(2*c/(row.length-1)-1)*side,y=1-2*r/(rows.length-1);
      attr.setXYZ(i,x,y*.76*Math.sqrt(Math.max(0,1-x*x)),side);
    }));
  }
}
function makeup(vertices,indices,marks,style,colors,attr){
  const {cheeks,shadow,brows,lips}=style;
  const blush=cheeks&&new T.Color(cheeks.color),shade=shadow&&new T.Color(shadow.color);
  const brow=brows&&new T.Color(brows.color),lip=lips&&new T.Color(lips.color),ink=new T.Color('#261b1c');
  const color=new T.Color();
  const cheek=marks['cheek_l.apple'],inner=marks['eye_l.inner'],outer=marks['eye_l.outer'],upper=marks['eye_l.upper'];
  const bin=marks['brow_l.inner'],arch=marks['brow_l.arch'],bout=marks['brow_l.outer'];
  const cupid=marks['mouth_upper.cupid_l'],mouth=marks['mouth_upper.corner_l'],bottom=marks['mouth_lower.center'];
  const top=marks['mouth_upper.center'];
  for(let i=0;i<indices.length;i++){
    const v=indices[i],x=Math.abs(vertices[i*3]),y=vertices[i*3+1],z=vertices[i*3+2];
    if(Math.abs(attr.getZ(v))>.5)continue;
    color.fromArray(colors,v*3);
    if(cheek && cheeks?.opacity){
      const radius=cheek.x*(.24+cheeks.radius*.69);
      const dx=(x-cheek.x)/radius,dy=(y-cheek.y-cheeks.lift*cheek.x*.28)/radius;
      const falloff=Math.exp(-1.65*(dx*dx+sq((dy-.24*dx)*1.4)+sq((z-cheek.z)/radius*.65)));
      color.lerp(blush,falloff*cheeks.opacity);
    }
    if(inner && upper && outer && (shadow?.opacity||shadow?.liner)){
      const w=outer.x-inner.x,t=(x-inner.x)/w,u=clamp(t),arc=4*u*(1-u);
      const center=inner.y+(outer.y-inner.y)*u;
      const dy=(y-center-(upper.y-(inner.y+outer.y)*.5)*arc)/w;
      const edge=smooth(-.26,.12,t)*(1-smooth(.9,1.27,t))*smooth(upper.z-w*.65,upper.z-w*.3,z);
      const amount=edge*smooth(-.13,.035,dy)*(1-smooth(.025,.2+.45*shadow.spread,dy));
      color.lerp(shade,amount*shadow.opacity);
      color.lerp(ink,edge*(1-smooth(.015,.055+.068*shadow.width,Math.abs(dy)))*shadow.liner);
    }
    if(bin&&arch&&bout&&brows?.opacity){
      const w=bout.x-bin.x,t=(x-bin.x)/w,u=clamp(t);
      const arc=(arch.y-(bin.y+bout.y)*.5+brows.lift*w*.2)*4*u*(1-u);
      const dy=Math.abs(y-(bin.y+(bout.y-bin.y)*u+arc));
      const thick=w*(.044+brows.thickness*.126)*(1-.58*u*u);
      const weight=smooth(-.1,.13,t)*(1-smooth(.82,1.08,t))*smooth(arch.z-w*.7,arch.z-w*.4,z);
      color.lerp(brow,brows.opacity*weight*(1-smooth(.32*thick,1.15*thick,dy)));
    }
    if(mouth&&top&&bottom&&lips?.opacity){
      const w=mouth.x,u=x/w,b=(.038+.14*lips.feather)*w;
      const peak=cupid?(cupid.y-top.y)*Math.exp(-sq((x-cupid.x)/(.23*w))):0;
      const y1=top.y+(mouth.y-top.y)*u*u+peak, y2=bottom.y+(mouth.y-bottom.y)*u*u;
      const m=smooth(y2-b,y2+b*.38,y)*(1-smooth(y1-b*.38,y1+b,y))*
        (1-smooth(.87,1.04,u))*smooth(mouth.z-w*.5,mouth.z,z);
      color.lerp(lip,m*lips.opacity);
      attr.setW(v,style.skin.roughness+( .64-.5*lips.gloss-style.skin.roughness)*m*lips.opacity);
    }
    color.toArray(colors,v*3);
  }
}

export function surfacePainter(data,geometry,headIds,redraw){
  const bind=data.materialHead&&decode(data.materialHead);
  const marks={};
  if(bind)for(const p of data.markers){
    if(p.kind==='landmark')marks[p.name]=at(bind,headIds.indexOf(p.vertex));
  }
  let attr,body;
  uniforms.mode.value=data.surface?1:data.kind==='humanoid'?0:2;
  uniforms.irisMap.value=texture('iris',redraw);
  if(data.surface){
    uniforms.browMap.value=texture('brows',redraw);
    uniforms.scatterMap.value=texture('sss',redraw);
    uniforms.lipMap.value=texture('mpfb_lips',redraw);
    uniforms.lidMap.value=texture('mpfb_eyelids',redraw);
    uniforms.oralMap.value=texture('mpfb_inside-mouth',redraw);
    uniforms.skinMap.value=texture('female',redraw);
    uniforms.secondMap.value=texture('male',redraw);
  }
  return (style,colors,overlay)=>{
    const pos=geometry.attributes.position.array;
    if(!attr){
      attr=new T.BufferAttribute(new Float32Array(pos.length/3*4),4);
      body=data.materialBody?decode(data.materialBody):pos.slice();
      const mucosa=new T.BufferAttribute(new Float32Array(pos.length/3*2),2);
      if(data.dental?.cavity)for(const i of decode(data.dental.cavity,Uint16Array))mucosa.setX(i,1);
      if(data.dental?.tongue)for(const i of decode(data.dental.tongue,Uint16Array))mucosa.setY(i,1);
      geometry.setAttribute('studioMouth',mucosa);
      geometry.setAttribute('studioEye',attr);
      geometry.setAttribute('studioBind',new T.BufferAttribute(body,3));
      setEyeCoords(data,body,attr);
    }
    uniforms.useLook.value=style.skin&&!overlay?1:0;
    if(!style.skin||overlay)return false;
    const s=style.skin;
    uniforms.complexion.value=s.complexion??.2;
    const lips=style.lips;
    if(lips){
      uniforms.lipTint.value.set(lips.color);
      uniforms.lipControl.value.set(lips.opacity,lips.gloss,lips.feather);
    }
    uniforms.skinParams.value.set(s.grain,s.specular??.42,s.scatter??.58,s.fuzz??.24);
    uniforms.browControl.value.set(0,1,0,1);
    const a=marks['brow_l.inner'],b=marks['brow_l.outer'],brows=style.brows;
    if(data.surface&&a&&b&&brows){
      uniforms.browTint.value.set(brows.color);
      const offset=at(body,headIds[0]).sub(at(bind,0));
      uniforms.browOrigin.value.set(a.x,a.y+offset.y,b.x-a.x,(b.y-a.y)/(b.x-a.x));
      uniforms.browControl.value.set(brows.opacity,.41+.84*brows.thickness,brows.lift-.43,Math.min(a.z,b.z)+offset.z-.017);
    }
    const base=new T.Color(style.skin.base),coat=style.coat;
    if(coat){
      uniforms.coatTint.value.set(coat.color);
      uniforms.coatParams.value.set(coat.opacity,coat.size,coat.stripe,coat.belly);
    }else uniforms.coatParams.value.set(0,0,0,0);
    for(let i=0;i<pos.length;i+=3){
      base.toArray(colors,i);
      attr.setW(i/3,style.skin.roughness);
    }
    for(const [i,e] of [style.eye_l,style.eye_r].entries()){
      if(!e)continue;
      uniforms.irisPair.value[i].set(e.iris);
      uniforms.innerPair.value[i].set(e.inner);
      uniforms.scleraPair.value[i].set(e.sclera);
      uniforms.irisShape.value[i].set(e.radius,e.pupil,e.ring,e.mix);
      uniforms.irisLight.value[i].set(e.fibers,e.gloss,e.slit||0,e.veins??.36);
    }
    if(bind)makeup(bind,headIds,marks,data.surface?{...style,brows:null,lips:null}:style,colors,attr);
    attr.needsUpdate=true;
    return true;
  };
}

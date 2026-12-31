// The artwork behind every page: dissolves between pictures and defocuses like a lens.
// WebGPU where the browser has it, WebGL2 with the same look elsewhere, crossfading images as a last resort.
// Scrolling draws nothing: `soft` canvases hold the same picture already defocused, and app.css fades them in with the page.
// It draws only while something else changes. ?gpu=webgpu|webgl|css forces one.

const reduce = matchMedia('(prefers-reduced-motion: reduce)')
const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x))

// Uniforms: size.xy, picture aspect, dissolve | parallax.xy, zoom, blur
const WGSL = /* wgsl */ `
struct U { size: vec2f, aspect: f32, t: f32, par: vec2f, zoom: f32, blur: f32 }
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var smp: sampler;
@group(0) @binding(2) var a: texture_2d<f32>;
@group(0) @binding(3) var b: texture_2d<f32>;
struct V { @builtin(position) pos: vec4f, @location(0) p: vec2f }
@vertex fn vs(@builtin(vertex_index) i: u32) -> V {
  let q = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return V(vec4f(q.x * 2 - 1, 1 - q.y * 2, 0, 1), q);
}
fn luma(c: vec3f) -> f32 { return dot(c, vec3f(.2126, .7152, .0722)); }
fn hash(p: vec2f) -> f32 { return fract(sin(dot(p, vec2f(12.9898, 78.233))) * 43758.5453); }
fn cover(p0: vec2f) -> vec2f {
  let f = vec2f(.5, .28);
  let p = (p0 - .5) / u.zoom + .5 + u.par;
  let ca = u.size.x / u.size.y;
  if (ca > u.aspect) { return vec2f(p.x, (p.y - f.y) * u.aspect / ca + f.y); }
  return vec2f((p.x - f.x) * ca / u.aspect + f.x, p.y);
}
@fragment fn scene(v: V) -> @location(0) vec4f {
  let next = textureSampleLevel(a, smp, cover(v.p), 0).rgb;
  let prev = textureSampleLevel(b, smp, v.p, 0).rgb;
  let late = (1 - luma(next)) * .55;
  let m = smoothstep(late, late + .45, u.t);
  return vec4f(mix(prev, next, m), 1);
}
@fragment fn shrink(v: V) -> @location(0) vec4f {
  let d = 1 / u.size;
  return (textureSampleLevel(a, smp, v.p + d * vec2f(-1, -1), 0) + textureSampleLevel(a, smp, v.p + d * vec2f(1, -1), 0)
        + textureSampleLevel(a, smp, v.p + d * vec2f(-1, 1), 0) + textureSampleLevel(a, smp, v.p + d * vec2f(1, 1), 0)) * .25;
}
@fragment fn bokeh(v: V) -> @location(0) vec4f {
  var sum = vec3f(0); var weight = 0.0;
  let r = u.blur * 60 / 1080 * u.size.y / u.size;
  for (var i = 0; i < 48; i++) {
    let k = f32(i); let q = sqrt((k + .5) / 48); let g = k * 2.399963;
    let c = textureSampleLevel(a, smp, v.p + vec2f(cos(g), sin(g)) * q * r, 0).rgb;
    let w = 1 + 5 * pow(luma(c), 4); sum += c * w; weight += w;
  }
  return vec4f(sum / weight, 1);
}
@fragment fn show(v: V) -> @location(0) vec4f {
  let c = mix(textureSampleLevel(a, smp, v.p, 0).rgb, textureSampleLevel(b, smp, v.p, 0).rgb, smoothstep(0, .22, u.blur));
  return vec4f(c * (1 - .5 * u.blur) + (hash(v.pos.xy) - .5) * .012, 1);
}`

const GLSL_HEAD = `#version 300 es
precision highp float;
uniform vec4 u0, u1; uniform sampler2D a, b; in vec2 p; out vec4 o;
#define SIZE u0.xy
#define BLUR u1.w
float luma(vec3 c) { return dot(c, vec3(.2126, .7152, .0722)); }
float hash(vec2 q) { return fract(sin(dot(q, vec2(12.9898, 78.233))) * 43758.5453); }
vec3 frame(sampler2D s, vec2 q) { return textureLod(s, vec2(q.x, 1. - q.y), 0.).rgb; }
`
const GLSL = {
  scene: `vec2 cover(vec2 q) {
  vec2 f = vec2(.5, .28); q = (q - .5) / u1.z + .5 + u1.xy;
  float ca = u0.x / u0.y, ia = u0.z;
  return ca > ia ? vec2(q.x, (q.y - f.y) * ia / ca + f.y) : vec2((q.x - f.x) * ca / ia + f.x, q.y);
}
void main() {
  vec3 next = textureLod(a, cover(p), 0.).rgb, prev = frame(b, p);
  float late = (1. - luma(next)) * .55;
  o = vec4(mix(prev, next, smoothstep(late, late + .45, u0.w)), 1.);
}`,
  shrink: `void main() { vec2 d = 1. / SIZE;
  o = vec4((frame(a, p + d * vec2(-1, -1)) + frame(a, p + d * vec2(1, -1)) + frame(a, p + d * vec2(-1, 1)) + frame(a, p + d * vec2(1, 1))) * .25, 1.); }`,
  bokeh: `void main() { vec3 sum = vec3(0); float weight = 0.; vec2 r = BLUR * 60. / 1080. * SIZE.y / SIZE;
  for (int i = 0; i < 48; i++) { float k = float(i), g = k * 2.399963;
    vec3 c = frame(a, p + vec2(cos(g), sin(g)) * sqrt((k + .5) / 48.) * r);
    float w = 1. + 5. * pow(luma(c), 4.); sum += c * w; weight += w; }
  o = vec4(sum / weight, 1.); }`,
  show: `void main() { vec3 c = mix(frame(a, p), frame(b, p), smoothstep(0., .22, BLUR));
  o = vec4(c * (1. - .5 * BLUR) + (hash(gl_FragCoord.xy) - .5) * .012, 1.); }`,
}

async function webgpu(canvas, soft, forced) {
  const adapter = await navigator.gpu?.requestAdapter()
  // A software adapter draws on the CPU, where WebGL2 may still have the real GPU.
  if (!adapter || (!forced && (adapter.isFallbackAdapter || adapter.info?.isFallbackAdapter ||
    /swiftshader|llvmpipe|software/i.test(`${adapter.info?.architecture} ${adapter.info?.description}`)))) return null
  const device = await adapter.requestDevice()
  const ctx = canvas.getContext('webgpu')
  if (!ctx) return null
  const out = navigator.gpu.getPreferredCanvasFormat(), mid = 'rgba8unorm'
  ctx.configure({ device, format: out, alphaMode: 'opaque' })
  const softs = soft.map(c => { const x = c.getContext('webgpu'); x.configure({ device, format: out, alphaMode: 'opaque' }); return x })
  const module = device.createShaderModule({ code: WGSL })
  const F = GPUShaderStage.FRAGMENT, T = GPUTextureUsage
  const layout = device.createBindGroupLayout({ entries: [
    { binding: 0, visibility: F, buffer: {} }, { binding: 1, visibility: F, sampler: {} },
    { binding: 2, visibility: F, texture: {} }, { binding: 3, visibility: F, texture: {} }] })
  const pipe = (entryPoint, format) => device.createRenderPipelineAsync({
    layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
    vertex: { module, entryPoint: 'vs' }, fragment: { module, entryPoint, targets: [{ format }] } })
  const [scene, shrink, bokeh, show] = await Promise.all([pipe('scene', mid), pipe('shrink', mid), pipe('bokeh', mid), pipe('show', out)])
  const smp = device.createSampler({ magFilter: 'linear', minFilter: 'linear' })
  const ubo = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })
  const tex = (w, h) => device.createTexture({ size: [w, h], format: mid, usage: T.TEXTURE_BINDING | T.RENDER_ATTACHMENT | T.COPY_SRC | T.COPY_DST })
  let S, P, Q, H, pic = tex(1, 1), size
  return {
    name: 'WebGPU', lost: device.lost,
    resize(w, h) {
      for (const t of [S, P, Q, H]) t?.destroy()
      size = [w, h]; S = tex(w, h); P = tex(w, h)
      const q = [Math.max(1, w >> 2), Math.max(1, h >> 2)]; Q = tex(...q); H = tex(...q)
    },
    picture(bmp) {
      pic.destroy(); pic = tex(bmp.width, bmp.height)
      device.queue.copyExternalImageToTexture({ source: bmp }, { texture: pic }, [bmp.width, bmp.height])
    },
    snapshot() {
      const e = device.createCommandEncoder(); e.copyTextureToTexture({ texture: S }, { texture: P }, size); device.queue.submit([e.finish()])
    },
    // Dissolves the picture; draw then puts it on the page's canvas or a soft one, at its own blur.
    scene(u) { this.run(u, pass => pass(scene, S, pic, P)) },
    draw(u, onto = -1) {
      this.run(u, pass => {
        if (u[7] > .002) { pass(shrink, Q, S, P); pass(bokeh, H, Q, P) }
        pass(show, (softs[onto] ?? ctx).getCurrentTexture(), S, H)
      })
    },
    run(u, passes) {
      device.queue.writeBuffer(ubo, 0, u)
      const e = device.createCommandEncoder()
      passes((pipeline, target, a, b) => {
        const r = e.beginRenderPass({ colorAttachments: [{ view: target.createView(), loadOp: 'clear', storeOp: 'store' }] })
        r.setPipeline(pipeline)
        r.setBindGroup(0, device.createBindGroup({ layout, entries: [{ binding: 0, resource: { buffer: ubo } }, { binding: 1, resource: smp },
          { binding: 2, resource: a.createView() }, { binding: 3, resource: b.createView() }] }))
        r.draw(3); r.end()
      })
      device.queue.submit([e.finish()])
    },
  }
}

function webgl(canvas, soft) {
  const gl = canvas.getContext('webgl2', { alpha: false, antialias: false, powerPreference: 'low-power' })
  if (!gl) return null
  const shader = (type, src) => {
    const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s)
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(s))
    return s
  }
  const vs = shader(gl.VERTEX_SHADER, `#version 300 es
out vec2 p; void main() { vec2 q = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2); p = q; gl_Position = vec4(q.x * 2. - 1., 1. - q.y * 2., 0, 1); }`)
  const programs = Object.fromEntries(Object.entries(GLSL).map(([name, body]) => {
    const id = gl.createProgram(); gl.attachShader(id, vs); gl.attachShader(id, shader(gl.FRAGMENT_SHADER, GLSL_HEAD + body)); gl.linkProgram(id)
    gl.useProgram(id); gl.uniform1i(gl.getUniformLocation(id, 'b'), 1)
    return [name, { id, u0: gl.getUniformLocation(id, 'u0'), u1: gl.getUniformLocation(id, 'u1') }]
  }))
  gl.bindVertexArray(gl.createVertexArray())
  const tex = (w, h) => {
    const t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t)
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null)
    for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v)
    return t
  }
  const target = (w, h) => {
    const t = tex(w, h), fb = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, fb)
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0)
    gl.clearColor(.078, .071, .059, 1); gl.clear(gl.COLOR_BUFFER_BIT)
    return { t, fb, w, h }
  }
  const softs = soft.map(c => c.getContext('2d', { alpha: false }))
  let S, P, Q, H, pic = tex(1, 1)
  return {
    name: 'WebGL2',
    lost: new Promise(r => canvas.addEventListener('webglcontextlost', r)),
    resize(w, h) {
      for (const t of [S, P, Q, H]) if (t) { gl.deleteTexture(t.t); gl.deleteFramebuffer(t.fb) }
      const q = [Math.max(1, w >> 2), Math.max(1, h >> 2)]
      S = target(w, h); P = target(w, h); Q = target(...q); H = target(...q)
    },
    picture(bmp) {
      gl.bindTexture(gl.TEXTURE_2D, pic); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, bmp)
    },
    snapshot() {
      gl.bindFramebuffer(gl.READ_FRAMEBUFFER, S.fb); gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, P.fb)
      gl.blitFramebuffer(0, 0, S.w, S.h, 0, 0, P.w, P.h, gl.COLOR_BUFFER_BIT, gl.NEAREST)
    },
    scene(u) { this.pass(u, 'scene', S, pic, P.t) },
    draw(u, onto = -1) {
      const small = softs[onto]?.canvas, to = small ?? canvas
      if (u[7] > .002) { this.pass(u, 'shrink', Q, S.t, P.t); this.pass(u, 'bokeh', H, Q.t, P.t) }
      this.pass(u, 'show', { fb: null, w: to.width, h: to.height }, S.t, H.t)
      if (small) softs[onto].drawImage(canvas, 0, canvas.height - small.height, small.width, small.height, 0, 0, small.width, small.height)
    },
    pass(u, name, to, a, b) {
        const g = programs[name]; gl.useProgram(g.id)
        gl.bindFramebuffer(gl.FRAMEBUFFER, to.fb); gl.viewport(0, 0, to.w, to.h)
        gl.uniform4f(g.u0, u[0], u[1], u[2], u[3]); gl.uniform4f(g.u1, u[4], u[5], u[6], u[7])
        gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, b); gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, a)
        gl.drawArrays(gl.TRIANGLES, 0, 3)
    },
  }
}

// Images stacked in the page: a plain crossfade, and dimming in place of defocus.
function css(el) {
  let turn = 0
  return {
    name: 'CSS',
    async show(url) {
      const mine = ++turn
      const img = new Image(); img.src = url
      await img.decode()
      if (mine !== turn) return
      el.append(img)
      await img.animate([{ opacity: 0 }, { opacity: 1 }], { duration: reduce.matches ? 0 : 700, easing: 'ease' }).finished
      if (mine === turn) el.replaceChildren(img)
    },
    blur(v) { el.style.opacity = 1 - .6 * v },
    point() {},
  }
}

async function createStage(el, want) {
  // A canvas keeps the first kind of context it is given, so each renderer tried gets new ones.
  let canvas, soft, gpu = null
  const fresh = () => {
    [canvas, ...soft] = ['', 'soft near', 'soft far'].map(c => Object.assign(document.createElement('canvas'), { className: c }))
    el.replaceChildren(canvas, ...soft)
  }
  if (!want || want === 'webgpu') { fresh(); gpu = await webgpu(canvas, soft, want === 'webgpu').catch(e => (console.warn('WebGPU:', e), null)) }
  if (!gpu && want !== 'css') try { fresh(); gpu = webgl(canvas, soft) } catch (e) { console.warn('WebGL2:', e) }
  if (!gpu) { el.replaceChildren(); return css(el) }

  const u = new Float32Array(8)
  let aspect = 16 / 9, started = 0, t = 1, blur = 0, blurTo = 0, tau = 110, px = 0, py = 0, pxTo = 0, pyTo = 0
  let raf = 0, last = 0, turn = 0, ready = false, held = false
  const DISSOLVE = 900, SOFT = [.3, 1]

  const size = () => {
    const d = Math.min(devicePixelRatio, 1.5), w = Math.round(el.clientWidth * d), h = Math.round(el.clientHeight * d)
    if (!w || !h || (canvas.width === w && canvas.height === h && ready)) return
    canvas.width = w; canvas.height = h; for (const c of soft) { c.width = w >> 2; c.height = h >> 2 }
    gpu.resize(w, h); t = 1; ready = true; wake()
  }
  const frame = now => {
    const dt = Math.min(50, now - last || 16); last = now; raf = 0
    if (el.inert) {
      // Don't finish an old pointer movement when a film returns to the page.
      last = 0; pxTo = px; pyTo = py; held = true
      return
    }
    if (el.style.visibility === 'hidden') return
    const near = (from, to, k) => Math.abs(to - from) < .0006 ? to : from + (to - from) * (1 - Math.exp(-dt / k))
    t = t < 1 ? clamp((now - started) / (reduce.matches ? 200 : DISSOLVE)) : 1
    blur = near(blur, blurTo, tau); px = near(px, pxTo, 260); py = near(py, pyTo, 260)
    const ease = 1 - (1 - t) ** 2
    // Pictures sit slightly enlarged, so parallax never shows an edge, and grow a touch as they defocus, as a lens does.
    u.set([canvas.width, canvas.height, aspect, ease, px * .006, py * .006, reduce.matches ? 1 : 1.015 + .035 * blur, blur])
    // The page's own picture last: WebGL2 borrows its canvas for the soft ones, which need this frame's scene first.
    gpu.scene(u); SOFT.forEach((b, i) => { u[7] = b; gpu.draw(u, i) }); u[7] = blur; gpu.draw(u)
    if (t < 1 || blur !== blurTo || px !== pxTo || py !== pyTo) wake(); else last = 0
  }
  const wake = () => { if (!raf && ready) raf = requestAnimationFrame(frame) }

  const observer = new ResizeObserver(size)
  observer.observe(el); size()
  gpu.lost.then(() => { observer.disconnect(); cancelAnimationFrame(raf); ready = false })
  return {
    name: gpu.name, lost: gpu.lost,
    resume() { if (held) { held = false; wake() } },
    async show(url) {
      const mine = ++turn
      const blob = await (await fetch(url)).blob()
      if (mine !== turn) return
      const bmp = await createImageBitmap(blob, { resizeWidth: Math.min(1920, Math.max(1280, canvas.width)), resizeQuality: 'high' })
      if (mine !== turn) return bmp.close()
      // Whatever is on screen now, even half dissolved, is what the next picture dissolves from.
      if (!el.inert) gpu.snapshot()
      gpu.picture(bmp); aspect = bmp.width / bmp.height; bmp.close()
      t = reduce.matches ? 1 : 0; started = performance.now(); wake()
    },
    blur(v, slow = false, from) { if (from > blur) blur = from; blurTo = clamp(v); tau = slow ? 190 : 110; wake() },
    point(x = px, y = py) {
      if (reduce.matches || x === pxTo && y === pyTo) return
      pxTo = x; pyTo = y; wake()
    },
  }
}

// Start the renderer only on a page with a picture. Loading a page needn't wait for the GPU.
export function artwork(el) {
  const want = new URLSearchParams(location.search).get('gpu')
  const manual = !CSS.supports('animation-timeline: scroll()')
  let stage, url = '', lens = 0, starting = false
  const scrolled = () => clamp(scrollY / (innerHeight * .5))
  function scroll() {
    document.getElementById('top')?.toggleAttribute('data-scrolled', scrollY > 60)
    if (!manual) return
    const s = scrolled()
    el.querySelectorAll('.soft').forEach((c, i) => c.style.opacity = i ? clamp((s - .3) / .7) : clamp(s / .35))
  }
  addEventListener('scroll', scroll, { passive: true })
  const play = 'a[href^="/play/"]'
  addEventListener('pointermove', e => {
    if (!url || el.inert || e.pointerType !== 'mouse') return
    // Let the picture settle under Play rather than drawing parallax into the opening.
    if (e.target.closest(play)) stage?.point()
    else stage?.point(e.clientX / innerWidth * 2 - 1, e.clientY / innerHeight * 2 - 1)
  }, { passive: true })
  async function start(backend) {
    starting = true
    stage = await createStage(el, backend)
    starting = false
    document.documentElement.dataset.gpu = stage.name
    stage.lost?.then(() => start(stage.name === 'WebGPU' ? 'webgl' : 'css'))
    scroll()
    stage.blur(lens)
    if (url) show(url)
  }
  function show(next) {
    url = next
    if (!url) { el.style.visibility = 'hidden'; return }
    if (starting) return
    if (!stage) return start(want)
    el.style.visibility = ''
    stage.show(url).catch(() => { if (url === next) el.style.visibility = 'hidden' })
  }
  const html = document.documentElement, page = document.getElementById('root')
  let covered, prepared
  // The renderer uses a bitmap; the cover needs a decoded image of its own.
  function prepare(e) {
    if (!url || prepared?.getAttribute('src') === url || !e.target.closest(play)) return
    prepared = new Image()
    prepared.src = url
    prepared.decode?.().catch(() => {})
  }
  page.addEventListener('pointerover', prepare)
  page.addEventListener('focusin', prepare)
  return {
    show,
    enter() {
      const player = document.getElementById('player')
      if (player.hasAttribute('data-on')) return
      player.querySelector('.p-still').hidden = true
      const card = document.activeElement.closest('.card, .now-card')?.querySelector('.pic')
      const logo = page.querySelector('.hero-copy h1 > :first-child')
      const bar = innerWidth - html.clientWidth
      place(player, card, logo)
      html.style.setProperty('--bar', `${bar}px`)
      el.inert = page.inert = true
      html.setAttribute('data-playing', '')
      player.inert = false
      player.offsetWidth
      player.setAttribute('data-on', '')
      player.focus({ preventScroll: true })
      covered = setTimeout(() => html.setAttribute('data-playing', 'covered'), 500)
    },
    leave() {
      const player = document.getElementById('player'), video = player.querySelector('video')
      // The stream goes away immediately. A canvas holds its last frame just for the return trip.
      if (video?.readyState >= 2 && !player.hasAttribute('data-cover')) {
        const still = player.querySelector('.p-still')
        still.width = video.videoWidth; still.height = video.videoHeight
        still.getContext('2d')?.drawImage(video, 0, 0)
        still.hidden = false
        // Give the still the same starting rectangle as the film before shrinking it.
        if (player.dataset.from === 'card') still.offsetWidth
      }
      if (document.fullscreenElement) document.exitFullscreen().catch(() => {})
      if (document.pictureInPictureElement) document.exitPictureInPicture().catch(() => {})
      clearTimeout(covered)
      // After a reload there is no page beneath the film yet. Reserve its scroll position until the rows return.
      if (!page.childElementCount && history.state?.y) page.style.setProperty('--return-height', `${innerHeight + history.state.y}px`)
      else page.style.removeProperty('--return-height')
      html.removeAttribute('data-playing')
      page.inert = el.inert = false
      player.inert = true
      player.removeAttribute('data-on')
      stage?.resume?.()
    },
    blur(value, moving) {
      lens = value
      stage?.blur(value, true, moving && !reduce.matches ? Math.max(.55, scrolled()) : 0)
    },
  }
}

// Both directions use the same origin. A card grows from its centre; on the hero the logo stays put.
function place(player, card, logo) {
  const r = card?.getBoundingClientRect(), w = innerWidth, h = innerHeight
  const seen = r && r.width && r.bottom > 40 && r.top < h - 40 && r.right > 40 && r.left < w - 40
  const l = logo?.getBoundingClientRect()
  for (const key of ['--base', '--name', '--tall']) player.style.removeProperty(key)
  const from = player.querySelector('.p-art .from'), img = seen && card.querySelector('img')
  if (img) from.src = img.src
  else from.removeAttribute('src')
  player.dataset.from = seen ? 'card' : 'page'
  if (seen) {
    const to = (width, y) => `translate(${r.left + r.width / 2 - w / 2}px, ${r.top + r.height / 2 - y}px) scale(${r.width / width})`
    const wide = Math.max(w, h * 16 / 9) * 1.015, tall = wide * 9 / 16
    player.style.setProperty('--art-from', to(wide, (h - tall) * .28 - .0033 * h + tall / 2))
    player.style.setProperty('--film-from', to(Math.min(w, h * 16 / 9), h / 2))
  } else if (l && h - l.bottom > 260 && l.top > 60) {
    player.style.setProperty('--base', `${h - l.bottom}px`)
    player.style.setProperty('--name', `${l.width}px`)
    player.style.setProperty('--tall', `${l.height}px`)
  }
}

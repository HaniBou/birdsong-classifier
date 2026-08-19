/* Birdsong — interface.
   Le navigateur capture, décode et dessine. Le serveur fait le traitement du
   signal et la prédiction : le spectrogramme affiché vient de lui, donc de la
   même fonction Python qu'à l'entraînement. */

const $ = (id) => document.getElementById(id);
const CSS = getComputedStyle(document.documentElement);
const coul = (n) => CSS.getPropertyValue(n).trim();

const etat = {
  buffer: null,      // AudioBuffer décodé, pour l'affichage et la lecture
  blob: null,        // fichier brut, tel qu'il partira au serveur
  nom: '',
  duree: 0,
  creneaux: [],      // [{debut, fin, statut}] issus de l'analyse
  info: null,
};

const mmss = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`;

function toast(message, ms = 5000) {
  const el = $('toast');
  el.textContent = message;
  el.hidden = false;
  clearTimeout(toast._t);
  toast._t = setTimeout(() => { el.hidden = true; }, ms);
}

// Aligne la résolution interne du canvas sur sa taille à l'écran, sinon tout
// est flou en haute densité ou avec un zoom.
function caler(canvas) {
  const r = canvas.getBoundingClientRect();
  const d = window.devicePixelRatio || 1;
  const [w, h] = [Math.round(r.width * d), Math.round(r.height * d)];
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  return { ctx: canvas.getContext('2d'), w, h, d };
}

// ---- Enveloppe ----------------------------------------------------------
// Min et max de chaque intervalle plutôt qu'un échantillon sur N : une note
// brève tomberait entre deux points et disparaîtrait.

function enveloppeBuffer(buffer, cols) {
  const d = buffer.getChannelData(0);
  const parCol = d.length / cols;
  const min = new Float32Array(cols), max = new Float32Array(cols);

  for (let c = 0; c < cols; c++) {
    const a = Math.floor(c * parCol);
    const b = Math.min(Math.floor((c + 1) * parCol), d.length);
    let lo = 0, hi = 0;
    for (let i = a; i < b; i++) {
      const v = d[i];
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
    min[c] = lo; max[c] = hi;
  }
  return { min, max };
}

// Pendant l'enregistrement on repart des seaux, remplis une fois à l'arrivée
// des blocs — refaire l'enveloppe du PCM complet à chaque image serait O(n).
function enveloppeSeaux(seaux, cols) {
  const n = seaux.min.length;
  const min = new Float32Array(cols), max = new Float32Array(cols);
  if (!n) return { min, max };

  const parCol = n / cols;
  for (let c = 0; c < cols; c++) {
    const a = Math.floor(c * parCol);
    const b = Math.max(a + 1, Math.min(Math.floor((c + 1) * parCol), n));
    let lo = 0, hi = 0;
    for (let i = a; i < b; i++) {
      if (seaux.min[i] < lo) lo = seaux.min[i];
      if (seaux.max[i] > hi) hi = seaux.max[i];
    }
    min[c] = lo; max[c] = hi;
  }
  return { min, max };
}

// 0 neutre · 1 détecté · 2 indéterminé · 3 silence
function statutsParColonne(cols) {
  const s = new Uint8Array(cols);
  if (!etat.creneaux.length || !etat.duree) return s;

  s.fill(3);
  for (const c of etat.creneaux) {
    const a = Math.max(0, Math.floor((c.debut / etat.duree) * cols));
    const b = Math.min(cols, Math.ceil((c.fin / etat.duree) * cols));
    const code = c.statut === 'detecte' ? 1 : 2;
    for (let i = a; i < b; i++) {
      // Les fenêtres se recouvrent : une détection l'emporte sur un doute.
      if (code === 1 || s[i] === 3) s[i] = code;
    }
  }
  return s;
}

// ---- Onde ---------------------------------------------------------------

function dessinerScope() {
  const { ctx, w, h, d } = caler($('toileOnde'));
  ctx.clearRect(0, 0, w, h);

  const cols = Math.max(1, Math.floor(w / (2 * d)));
  const enveloppe = micro.actif ? enveloppeSeaux(micro.seaux, cols)
                  : etat.buffer ? enveloppeBuffer(etat.buffer, cols)
                  : null;

  ctx.strokeStyle = 'rgba(255,255,255,.035)';
  ctx.lineWidth = 1;
  for (let f = 0.25; f < 1; f += 0.25) {
    const x = Math.round(w * f) + .5;
    ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke();
  }
  ctx.strokeStyle = 'rgba(255,255,255,.07)';
  ctx.beginPath(); ctx.moveTo(0, Math.round(h / 2) + .5);
  ctx.lineTo(w, Math.round(h / 2) + .5); ctx.stroke();

  if (!enveloppe) return;

  // L'onde porte le résultat de la classification, ce qui évite une frise
  // séparée sous le graphe.
  const statuts = micro.actif ? new Uint8Array(cols) : statutsParColonne(cols);
  const teintes = [
    micro.actif ? coul('--fg') : '#b7bcc2',
    coul('--ok'),
    coul('--warn'),
    coul('--fg-3'),
  ];

  const largeur = w / cols;
  const demi = h / 2;
  const marge = 0.88;

  let teinteCourante = -1;
  for (let c = 0; c < cols; c++) {
    if (statuts[c] !== teinteCourante) {
      teinteCourante = statuts[c];
      ctx.fillStyle = teintes[teinteCourante];
    }
    const haut = demi - enveloppe.max[c] * demi * marge;
    const hauteur = Math.max(d, (enveloppe.max[c] - enveloppe.min[c]) * demi * marge);
    ctx.fillRect(c * largeur, haut, Math.max(d, largeur - d), hauteur);
  }
}

// ---- Spectrogramme ------------------------------------------------------

// Magma : luminosité croissante monotone, contrairement à un arc-en-ciel où
// le vert paraît plus lumineux que le rouge alors qu'il code moins.
const PALETTE = (() => {
  const points = [
    [0.00,   4,   3,  10], [0.15,  30,  17,  70], [0.35,  97,  25, 110],
    [0.55, 168,  46,  96], [0.75, 231,  93,  49], [0.90, 251, 160,  42],
    [1.00, 252, 253, 191],
  ];
  const lut = new Uint8ClampedArray(768);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let k = 0;
    while (k < points.length - 2 && t > points[k + 1][0]) k++;
    const [t0, r0, g0, b0] = points[k], [t1, r1, g1, b1] = points[k + 1];
    const f = (t - t0) / (t1 - t0);
    lut[i * 3] = r0 + (r1 - r0) * f;
    lut[i * 3 + 1] = g0 + (g1 - g0) * f;
    lut[i * 3 + 2] = b0 + (b1 - b0) * f;
  }
  return lut;
})();

let melCourant = null;

function dessinerSpectro() {
  const { ctx, w, h } = caler($('toileSpectro'));
  ctx.clearRect(0, 0, w, h);

  if (!melCourant) {
    ctx.strokeStyle = 'rgba(255,255,255,.035)';
    for (let f = 0.25; f < 1; f += 0.25) {
      const y = Math.round(h * f) + .5;
      ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke();
    }
    $('freqs').innerHTML = '';
    return;
  }

  const mel = melCourant;
  const binaire = atob(mel.donnees);
  const octets = new Uint8Array(binaire.length);
  for (let i = 0; i < binaire.length; i++) octets[i] = binaire.charCodeAt(i);

  // Peint à la résolution native dans un canvas hors écran, puis étiré : sinon
  // il faudrait interpoler à la main.
  const hors = document.createElement('canvas');
  hors.width = mel.n_frames; hors.height = mel.n_mels;
  const img = hors.getContext('2d').createImageData(mel.n_frames, mel.n_mels);

  for (let m = 0; m < mel.n_mels; m++) {
    const ligne = mel.n_mels - 1 - m;   // l'axe y du canvas descend
    for (let f = 0; f < mel.n_frames; f++) {
      const v = octets[m * mel.n_frames + f];
      const p = (ligne * mel.n_frames + f) * 4;
      img.data[p] = PALETTE[v * 3];
      img.data[p + 1] = PALETTE[v * 3 + 1];
      img.data[p + 2] = PALETTE[v * 3 + 2];
      img.data[p + 3] = 255;
    }
  }
  hors.getContext('2d').putImageData(img, 0, 0);

  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(hors, 0, 0, w, h);

  // Graduations placées sur l'échelle mel, pas linéairement.
  const versMel = (f) => 2595 * Math.log10(1 + f / 700);
  const [m0, m1] = [versMel(mel.fmin), versMel(mel.fmax)];
  $('freqs').innerHTML = [15000, 10000, 6000, 3000, 1500, 700, 300]
    .filter((f) => f > mel.fmin && f < mel.fmax)
    .map((f) => {
      const y = (1 - (versMel(f) - m0) / (m1 - m0)) * 100;
      const t = f >= 1000 ? `${f / 1000}k` : f;
      return `<span style="top:${y.toFixed(2)}%">${t}</span>`;
    }).join('');
}

// ---- Chargement ---------------------------------------------------------

const ctxAudio = () => (window._ac ||= new (window.AudioContext || window.webkitAudioContext)());

async function chargerSon(blob, nom) {
  etat.blob = blob;
  etat.nom = nom;
  etat.creneaux = [];
  melCourant = null;

  try {
    // decodeAudioData consomme l'ArrayBuffer, d'où la copie : le blob doit
    // rester intact pour l'envoi au serveur.
    etat.buffer = await ctxAudio().decodeAudioData(await blob.arrayBuffer());
  } catch (e) {
    toast("Le navigateur ne sait pas décoder ce format — l'analyse serveur reste possible.");
    etat.buffer = null;
  }
  etat.duree = etat.buffer ? etat.buffer.duration : 0;

  $('repos').hidden = true;
  $('scope').classList.remove('vierge');
  $('btnEffacer').hidden = false;
  $('btnAnalyser').disabled = false;
  $('btnLecture').disabled = false;
  $('panResultats').hidden = true;
  $('metaSpectro').textContent = '—';

  $('lecteur').src = URL.createObjectURL(blob);
  $('tTotal').textContent = mmss(etat.duree);
  $('tCourant').textContent = '0:00';
  $('metaSignal').textContent = etat.buffer
    ? `${nom} · ${etat.duree.toFixed(1)}s · ${(etat.buffer.sampleRate / 1000).toFixed(1)}kHz`
    : nom;
  $('regle').innerHTML = etat.duree
    ? [0, .25, .5, .75, 1].map((f) => `<span>${mmss(etat.duree * f)}</span>`).join('')
    : '';

  mesurerNiveau();
  dessinerScope();
  dessinerSpectro();
}

// Crête et RMS côté navigateur : savoir tout de suite s'il y a du signal,
// avant d'envoyer quoi que ce soit.
function mesurerNiveau() {
  if (!etat.buffer) { $('lectures').innerHTML = ''; return; }

  const d = etat.buffer.getChannelData(0);
  let crete = 0, somme = 0;
  for (let i = 0; i < d.length; i++) {
    const a = Math.abs(d[i]);
    if (a > crete) crete = a;
    somme += d[i] * d[i];
  }
  const rms = Math.sqrt(somme / d.length);
  const db = 20 * Math.log10(Math.max(crete, 1e-9));
  const faible = crete < 0.02;

  $('lectures').innerHTML =
    `crête <b class="${crete < 1e-3 ? 'alerte' : ''}">${crete.toFixed(4)}</b>` +
    `&nbsp;&nbsp;rms <b>${rms.toFixed(4)}</b>` +
    `&nbsp;&nbsp;<b class="${faible ? 'alerte' : ''}">${db.toFixed(1)} dB</b>`;
}

function reinitialiser() {
  $('lecteur').pause();
  etat.buffer = etat.blob = null;
  etat.creneaux = [];
  etat.duree = 0;
  melCourant = null;

  $('repos').hidden = false;
  $('scope').classList.add('vierge');
  $('btnEffacer').hidden = true;
  $('btnAnalyser').disabled = true;
  $('btnLecture').disabled = true;
  $('teteLecture').hidden = true;
  $('panResultats').hidden = true;
  $('metaSignal').textContent = '';
  $('metaSpectro').textContent = '—';
  $('regle').innerHTML = '';
  $('lectures').innerHTML = '';
  $('tTotal').textContent = $('tCourant').textContent = '0:00';

  dessinerScope();
  dessinerSpectro();
}

// ---- Analyse ------------------------------------------------------------

async function lancerAnalyse() {
  if (!etat.blob) return;
  const bouton = $('btnAnalyser');
  bouton.classList.add('occupe');

  const corps = new FormData();
  corps.append('fichier', etat.blob, etat.nom || 'son.wav');
  corps.append('seuil_confiance', $('curConfiance').value);
  corps.append('seuil_rms', $('curRms').value);
  corps.append('hop_s', $('curHop').value);

  try {
    const rep = await fetch('/api/analyse', { method: 'POST', body: corps });
    const data = await rep.json();
    if (!rep.ok) { toast(data.erreur || `Erreur serveur (${rep.status})`); return; }
    afficherResultats(data);
  } catch (e) {
    toast('Serveur injoignable. Le processus python tourne-t-il toujours ?');
  } finally {
    bouton.classList.remove('occupe');
  }
}

function afficherResultats(data) {
  // Le serveur fait foi pour la durée : lui a rééchantillonné à 32 kHz, le
  // navigateur a décodé au débit d'origine.
  etat.duree = data.duree;

  const largeur = etat.info ? etat.info.audio.clip_duration_s : 5;
  etat.creneaux = data.fenetres
    .filter((f) => f.statut !== 'silence')
    .map((f) => ({ debut: f.t, fin: f.t + largeur, statut: f.statut }));

  melCourant = data.mel;
  dessinerScope();
  dessinerSpectro();

  $('metaSpectro').textContent =
    `${data.mel.n_mels} × ${data.mel.n_frames} · ${data.mel.fmin}–${data.mel.fmax} Hz`;

  const utiles = data.fenetres.filter((f) => f.statut !== 'silence').length;
  $('metaResultats').textContent =
    `${data.fenetres.length} fenêtres · ${utiles} exploitables · ${data.duree.toFixed(1)}s`;

  $('verdict').innerHTML = data.synthese.length
    ? data.synthese.map((s) => `
        <div class="vrow">
          <span class="vnom">${s.fr}</span>
          <span class="vdet">${s.fenetres} fen · moy ${(s.confiance * 100).toFixed(0)}% · max ${(s.confiance_max * 100).toFixed(0)}%</span>
          <div class="vbar"><i style="width:${(s.confiance * 100).toFixed(0)}%"></i></div>
        </div>`).join('')
    : `<div class="vvide">Aucune espèce au-dessus de <b>${(data.seuils.confiance * 100).toFixed(0)} %</b>.
        ${utiles === 0
          ? 'Toutes les fenêtres sont sous le seuil d\'énergie — baissez le RMS, ou le signal est trop faible.'
          : 'Baissez le seuil de confiance pour voir les hypothèses, en gardant en tête qu\'elles peuvent n\'être que du bruit mal rangé.'}
      </div>`;

  $('corpsTable').innerHTML = data.fenetres.map((f) => {
    if (f.statut === 'silence') {
      return `<tr class="mute">
        <td class="n">${f.t.toFixed(1)}</td>
        <td colspan="3">silence</td>
        <td class="n">${f.rms.toFixed(4)}</td><td></td></tr>`;
    }
    const top = f.top3[0];
    const sur = f.statut === 'detecte';
    return `<tr>
      <td class="n">${f.t.toFixed(1)}</td>
      <td class="esp ${sur ? '' : 'doute'}">${sur ? top.fr : `indéterminé — ${top.fr}`}</td>
      <td class="n"><span class="cbar ${sur ? '' : 'doute'}" style="--p:${(f.confiance * 100).toFixed(0)}%">${(f.confiance * 100).toFixed(0)}%</span></td>
      <td class="n">${(f.marge * 100).toFixed(0)}</td>
      <td class="n">${f.rms.toFixed(4)}</td>
      <td class="alt">${f.top3.slice(1).map((a) => `${a.fr} ${(a.p * 100).toFixed(0)}%`).join('  ·  ')}</td>
    </tr>`;
  }).join('');

  $('panResultats').hidden = false;

  if (data.niveau.crete < 1e-3) {
    toast('Signal quasi nul : le micro était probablement coupé.', 7000);
  }
}

// ---- Lecture ------------------------------------------------------------

const lecteur = $('lecteur');

function basculerLecture() {
  if ($('btnLecture').disabled) return;
  lecteur.paused ? lecteur.play() : lecteur.pause();
}

function icones(joue) {
  document.querySelector('.ico-play').hidden = joue;
  document.querySelector('.ico-pause').hidden = !joue;
}

$('btnLecture').addEventListener('click', basculerLecture);
lecteur.addEventListener('play', () => icones(true));
lecteur.addEventListener('pause', () => icones(false));
lecteur.addEventListener('ended', () => { icones(false); $('teteLecture').hidden = true; });

lecteur.addEventListener('timeupdate', () => {
  const d = lecteur.duration || etat.duree;
  if (!d) return;
  $('tCourant').textContent = mmss(lecteur.currentTime);
  const tete = $('teteLecture');
  tete.hidden = false;
  tete.style.left = `${(lecteur.currentTime / d) * 100}%`;
});

$('toileOnde').addEventListener('click', (e) => {
  const d = lecteur.duration || etat.duree;
  if (!d || micro.actif) return;
  const r = e.currentTarget.getBoundingClientRect();
  lecteur.currentTime = ((e.clientX - r.left) / r.width) * d;
});

// ---- Fichiers -----------------------------------------------------------

const EXT = /\.(wav|mp3|flac|ogg|m4a|aac|opus|aiff?)$/i;
let compteurDrag = 0;   // dragenter/leave se déclenchent aussi sur les enfants

window.addEventListener('dragenter', (e) => {
  e.preventDefault();
  if (++compteurDrag === 1) $('depotVoile').classList.add('actif');
});
window.addEventListener('dragover', (e) => e.preventDefault());
window.addEventListener('dragleave', (e) => {
  e.preventDefault();
  if (--compteurDrag <= 0) { compteurDrag = 0; $('depotVoile').classList.remove('actif'); }
});
window.addEventListener('drop', (e) => {
  e.preventDefault();
  compteurDrag = 0;
  $('depotVoile').classList.remove('actif');

  const f = e.dataTransfer.files[0];
  if (!f) return;
  if (!f.type.startsWith('audio/') && !EXT.test(f.name)) {
    toast('Ce fichier ne ressemble pas à de l\'audio.');
    return;
  }
  chargerSon(f, f.name);
});

$('btnParcourir').addEventListener('click', (e) => {
  e.stopPropagation();
  $('inputFichier').click();
});

$('inputFichier').addEventListener('change', (e) => {
  const f = e.target.files[0];
  if (f) chargerSon(f, f.name);
  e.target.value = '';        // pour pouvoir recharger deux fois le même
});

$('btnEffacer').addEventListener('click', reinitialiser);
$('btnAnalyser').addEventListener('click', lancerAnalyse);

// ---- Micro --------------------------------------------------------------

const micro = {
  flux: null, ctx: null, noeud: null,
  morceaux: [], seaux: { min: [], max: [] },
  seau: { n: 0, taille: 0, lo: 0, hi: 0 },
  creteFrame: 0, sr: 0, actif: false, debut: 0,
};

async function demarrerMicro() {
  try {
    micro.flux = await navigator.mediaDevices.getUserMedia({
      audio: {
        // Traitements désactivés : ils sont réglés pour la voix. Le débruitage
        // rabote les hautes fréquences où chantent les oiseaux, et l'AGC écrase
        // la dynamique.
        echoCancellation: false, noiseSuppression: false, autoGainControl: false,
      },
    });
  } catch (e) {
    toast(e.name === 'NotAllowedError'
      ? "Accès micro refusé — autorisez-le depuis la barre d'adresse."
      : `Micro indisponible (${e.name}). Une autre application l'utilise peut-être.`);
    return;
  }

  micro.ctx = new (window.AudioContext || window.webkitAudioContext)();
  micro.sr = micro.ctx.sampleRate;
  micro.morceaux = [];
  micro.seaux = { min: [], max: [] };
  micro.seau = { n: 0, taille: Math.round(micro.sr / 60), lo: 0, hi: 0 };

  await micro.ctx.audioWorklet.addModule('/recorder-worklet.js');

  const source = micro.ctx.createMediaStreamSource(micro.flux);
  micro.noeud = new AudioWorkletNode(micro.ctx, 'capture');
  micro.noeud.port.onmessage = (e) => accumuler(e.data);

  // Le graphe ne tourne que s'il aboutit à la destination, mais un gain nul
  // évite que le micro ressorte dans les haut-parleurs.
  const muet = micro.ctx.createGain();
  muet.gain.value = 0;
  source.connect(micro.noeud).connect(muet).connect(micro.ctx.destination);

  micro.actif = true;
  micro.debut = performance.now();

  etat.buffer = etat.blob = null;
  etat.creneaux = [];
  etat.duree = 0;
  melCourant = null;

  $('repos').hidden = true;
  $('scope').classList.add('vierge');
  $('hud').hidden = false;
  $('btnEnreg').classList.add('actif');
  $('btnEffacer').hidden = true;
  $('btnAnalyser').disabled = true;
  $('btnLecture').disabled = true;
  $('teteLecture').hidden = true;
  $('panResultats').hidden = true;
  $('metaSignal').textContent = `capture ${(micro.sr / 1000).toFixed(1)} kHz · traitements désactivés`;
  $('regle').innerHTML = '';
  $('lectures').innerHTML = '';
  dessinerSpectro();

  boucleAffichage();
}

// Appelé toutes les ~2,7 ms : rien de coûteux ici.
function accumuler(chunk) {
  micro.morceaux.push(chunk);
  const s = micro.seau;
  let crete = 0;

  for (let i = 0; i < chunk.length; i++) {
    const v = chunk[i];
    if (v < s.lo) s.lo = v;
    if (v > s.hi) s.hi = v;
    const a = v < 0 ? -v : v;
    if (a > crete) crete = a;

    if (++s.n >= s.taille) {
      micro.seaux.min.push(s.lo);
      micro.seaux.max.push(s.hi);
      s.n = 0; s.lo = 0; s.hi = 0;
    }
  }
  if (crete > micro.creteFrame) micro.creteFrame = crete;
}

function boucleAffichage() {
  if (!micro.actif) return;
  requestAnimationFrame(boucleAffichage);

  const crete = micro.creteFrame;
  micro.creteFrame = 0;
  const db = 20 * Math.log10(Math.max(crete, 1e-9));   // 60 dB de dynamique

  $('vuJauge').style.width = `${Math.max(0, Math.min(100, ((db + 60) / 60) * 100)).toFixed(1)}%`;
  $('vuVal').textContent = db > -59 ? `${db.toFixed(0)} dB` : 'muet';
  const piste = $('vuJauge').parentElement;
  piste.classList.toggle('fort', crete > 0.02 && crete < 0.95);
  piste.classList.toggle('sature', crete >= 0.95);

  $('chronoEnreg').textContent = mmss((performance.now() - micro.debut) / 1000);
  dessinerScope();
}

async function arreterMicro() {
  micro.actif = false;
  micro.flux.getTracks().forEach((t) => t.stop());
  micro.noeud.port.onmessage = null;
  const sr = micro.sr;
  await micro.ctx.close();

  $('hud').hidden = true;
  $('btnEnreg').classList.remove('actif');
  $('vuJauge').style.width = '0%';
  $('vuVal').textContent = '—';
  $('vuJauge').parentElement.className = 'vu-piste';

  const total = micro.morceaux.reduce((n, m) => n + m.length, 0);
  if (total < sr * 0.5) {
    micro.morceaux = [];
    reinitialiser();
    toast('Enregistrement trop court (moins d\'une demi-seconde).');
    return;
  }

  const pcm = new Float32Array(total);
  let o = 0;
  for (const m of micro.morceaux) { pcm.set(m, o); o += m.length; }
  micro.morceaux = [];

  const t = new Date().toTimeString().slice(0, 8).replace(/:/g, '');
  await chargerSon(encoderWav(pcm, sr), `micro-${t}.wav`);
  lancerAnalyse();
}

const basculerMicro = () => (micro.actif ? arreterMicro() : demarrerMicro());
$('btnEnreg').addEventListener('click', basculerMicro);
$('btnCapture').addEventListener('click', basculerMicro);

// WAV plutôt que MediaRecorder : celui-ci produit du WebM/Opus, que libsndfile
// n'ouvre pas sans ffmpeg. 30 s font ~2,8 Mo, négligeable en local.
function encoderWav(pcm, sampleRate) {
  const tampon = new ArrayBuffer(44 + pcm.length * 2);
  const v = new DataView(tampon);
  const txt = (p, s) => { for (let i = 0; i < s.length; i++) v.setUint8(p + i, s.charCodeAt(i)); };

  txt(0, 'RIFF');
  v.setUint32(4, 36 + pcm.length * 2, true);   // true = petit-boutiste
  txt(8, 'WAVEfmt ');
  v.setUint32(16, 16, true);
  v.setUint16(20, 1, true);                    // PCM non compressé
  v.setUint16(22, 1, true);                    // mono
  v.setUint32(24, sampleRate, true);
  v.setUint32(28, sampleRate * 2, true);
  v.setUint16(32, 2, true);
  v.setUint16(34, 16, true);
  txt(36, 'data');
  v.setUint32(40, pcm.length * 2, true);

  for (let i = 0; i < pcm.length; i++) {
    // Écrêtage : un float hors de [-1, 1] déborderait l'entier 16 bits et se
    // replierait en craquement.
    const x = Math.max(-1, Math.min(1, pcm[i]));
    v.setInt16(44 + i * 2, x < 0 ? x * 0x8000 : x * 0x7fff, true);
  }
  return new Blob([tampon], { type: 'audio/wav' });
}

// ---- Seuils, raccourcis, démarrage --------------------------------------

const relier = (id, sortie, format) => {
  const el = $(id);
  const maj = () => { $(sortie).textContent = format(parseFloat(el.value)); };
  el.addEventListener('input', maj);
  maj();
};

relier('curConfiance', 'vConfiance', (v) => v.toFixed(2));
relier('curRms', 'vRms', (v) => v.toFixed(3));
relier('curHop', 'vHop', (v) => `${v.toFixed(1)}s`);

document.addEventListener('keydown', (e) => {
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  if (/^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName)) return;

  if (e.code === 'Space') { e.preventDefault(); basculerLecture(); }
  else if (e.key === 'r' || e.key === 'R') { e.preventDefault(); basculerMicro(); }
  else if (e.key === 'Enter' && !$('btnAnalyser').disabled) lancerAnalyse();
  else if (e.key === 'Escape' && !micro.actif && etat.blob) reinitialiser();
});

// La taille interne d'un canvas est en pixels : il faut le redessiner.
let minuteur;
window.addEventListener('resize', () => {
  clearTimeout(minuteur);
  minuteur = setTimeout(() => { dessinerScope(); dessinerSpectro(); }, 100);
});

(async function demarrer() {
  $('scope').classList.add('vierge');
  dessinerScope();
  dessinerSpectro();

  try {
    const info = await (await fetch('/api/info')).json();
    etat.info = info;

    $('barMeta').textContent =
      `${info.modele.run} · ${info.modele.device} · ${info.especes.length} esp`;
    $('barMeta').title =
      `${info.modele.architecture} — epoch ${info.modele.epoch} — F1 val ${info.modele.f1_val}`;

    for (const [id, val] of [['curConfiance', info.seuils.confiance],
                             ['curRms', info.seuils.rms],
                             ['curHop', info.seuils.hop_s]]) {
      $(id).value = val;
      $(id).dispatchEvent(new Event('input'));
    }
  } catch (e) {
    $('barMeta').textContent = 'serveur injoignable';
    toast('Impossible de joindre le serveur.');
  }
})();

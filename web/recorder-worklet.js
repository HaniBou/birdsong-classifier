/* Capture micro : recopie chaque bloc vers le thread principal.
   Un AudioWorklet tourne à priorité temps réel, donc aucun bloc n'est perdu
   quand la page est occupée à dessiner. Ce process() s'exécute toutes les
   128 frames : rien d'autre ne doit y entrer. */
class CaptureProcessor extends AudioWorkletProcessor {
  process(entrees) {
    const canal = entrees[0] && entrees[0][0];
    if (canal) {
      // Copie : le tampon d'origine est réutilisé au bloc suivant.
      this.port.postMessage(new Float32Array(canal));
    }
    return true;
  }
}

registerProcessor('capture', CaptureProcessor);

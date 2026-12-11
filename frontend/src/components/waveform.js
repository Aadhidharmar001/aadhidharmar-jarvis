export class CircularWaveform {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.mode = "idle"; // idle | listening | thinking | speaking | waiting_for_approval | failed
    this.phase = 0;
    this._raf = null;
  }

  setMode(mode) {
    this.mode = mode || "idle";
  }

  start() {
    const draw = () => {
      this._render();
      this._raf = requestAnimationFrame(draw);
    };
    draw();
  }

  _render() {
    const { ctx, canvas } = this;
    const w = canvas.width;
    const h = canvas.height;
    const cx = w / 2;
    const cy = h / 2;

    ctx.clearRect(0, 0, w, h);
    this.phase += this.mode === "idle" ? 0.02 : 0.08;

    const colorMap = {
      idle: "#00e5ff",
      listening: "#00e676",
      thinking: "#2979ff",
      planning: "#2979ff",
      executing: "#00e5ff",
      speaking: "#00e5ff",
      waiting_for_approval: "#ffab00",
      failed: "#ff5252",
    };
    const strokeColor = colorMap[this.mode] || "#00e5ff";

    // Outer dashed ring
    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate(this.phase * 0.4);
    ctx.strokeStyle = "rgba(0, 229, 255, 0.28)";
    ctx.lineWidth = 2;
    ctx.setLineDash([8, 8]);
    ctx.beginPath();
    ctx.arc(0, 0, 82, 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();

    // Animated radial waveform
    const bars = 48;
    const baseRadius = 56;
    const amp =
      this.mode === "listening" || this.mode === "speaking"
        ? 18
        : this.mode === "thinking" || this.mode === "executing"
        ? 11
        : 4;

    ctx.strokeStyle = strokeColor;
    ctx.lineWidth = 2.5;
    for (let i = 0; i < bars; i++) {
      const angle = (i / bars) * Math.PI * 2;
      const wave = Math.sin(angle * 4 + this.phase * 2) * Math.cos(angle * 2 - this.phase);
      const len = baseRadius + Math.abs(wave) * amp;
      const x1 = cx + Math.cos(angle) * (baseRadius - 4);
      const y1 = cy + Math.sin(angle) * (baseRadius - 4);
      const x2 = cx + Math.cos(angle) * len;
      const y2 = cy + Math.sin(angle) * len;
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
    }

    // Core orb
    const grad = ctx.createRadialGradient(cx, cy, 4, cx, cy, 34);
    grad.addColorStop(0, strokeColor);
    grad.addColorStop(1, "rgba(4, 8, 20, 0.1)");
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.arc(cx, cy, 34, 0, Math.PI * 2);
    ctx.fill();
  }
}

// Interactive square photo cropper canvas component.
// Produces exact integer pixel coordinates [left, top, right, bottom] in source image space
// matching src.preprocessing.load_image(..., crop=...).

import { clamp } from "./math.js";

const HANDLE_RADIUS = 8;

export class SquareCropper {
  constructor(canvas, onChange = null) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.onChange = onChange;

    this.image = null;
    this.imgW = 0;
    this.imgH = 0;

    // Display layout metrics in CSS pixels
    this.baseScale = 1;
    this.scale = 1;
    this.zoom = 1;
    this.panX = 0;
    this.panY = 0;
    this.offsetX = 0;
    this.offsetY = 0;
    this.drawW = 0;
    this.drawH = 0;

    // Square crop in source image coordinates
    this.crop = { x: 0, y: 0, size: 16 };

    this._dragAction = null; // null | "pan" | "move" | "nw" | "ne" | "sw" | "se"
    this._dragStart = null;

    this._bindEvents();
  }

  setImage(imgElement) {
    this.image = imgElement;
    this.imgW = imgElement.naturalWidth || imgElement.width;
    this.imgH = imgElement.naturalHeight || imgElement.height;
    this.resetCrop();
  }

  clear() {
    this.image = null;
    this.imgW = 0;
    this.imgH = 0;
    this.render();
  }

  resetZoom() {
    this.zoom = 1;
    this.panX = 0;
    this.panY = 0;
    this._notify();
    this.render();
  }

  resetCrop() {
    if (!this.image) return;
    this.zoom = 1;
    this.panX = 0;
    this.panY = 0;
    const side = Math.min(this.imgW, this.imgH);
    this.crop = {
      x: Math.floor((this.imgW - side) / 2),
      y: Math.floor((this.imgH - side) / 2),
      size: side,
    };
    this._notify();
    this.render();
  }

  getCropRect() {
    if (!this.image) return null;
    const left = Math.round(this.crop.x);
    const top = Math.round(this.crop.y);
    const side = Math.max(16, Math.round(this.crop.size));
    const clampedLeft = clamp(left, 0, Math.max(0, this.imgW - side));
    const clampedTop = clamp(top, 0, Math.max(0, this.imgH - side));
    const clampedSide = Math.min(
      side,
      this.imgW - clampedLeft,
      this.imgH - clampedTop
    );
    return [
      clampedLeft,
      clampedTop,
      clampedLeft + clampedSide,
      clampedTop + clampedSide,
    ];
  }

  _notify() {
    if (this.onChange) {
      this.onChange(this.getCropRect(), this.imgW, this.imgH, this.zoom);
    }
  }

  _computeLayout() {
    const cssW = this.canvas.clientWidth || 260;
    const cssH = this.canvas.clientHeight || 190;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    if (
      this.canvas.width !== Math.round(cssW * dpr) ||
      this.canvas.height !== Math.round(cssH * dpr)
    ) {
      this.canvas.width = Math.round(cssW * dpr);
      this.canvas.height = Math.round(cssH * dpr);
    }
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    if (!this.image) return { cssW, cssH };
    const pad = 6;
    const availW = Math.max(10, cssW - pad * 2);
    const availH = Math.max(10, cssH - pad * 2);
    this.baseScale = Math.min(availW / this.imgW, availH / this.imgH);
    this.scale = this.baseScale * this.zoom;
    this.drawW = this.imgW * this.scale;
    this.drawH = this.imgH * this.scale;

    const maxPanX = Math.max(0, (this.drawW - availW) * 0.5);
    const maxPanY = Math.max(0, (this.drawH - availH) * 0.5);
    this.panX = clamp(this.panX, -maxPanX, maxPanX);
    this.panY = clamp(this.panY, -maxPanY, maxPanY);

    this.offsetX = (cssW - this.drawW) * 0.5 + this.panX;
    this.offsetY = (cssH - this.drawH) * 0.5 + this.panY;
    return { cssW, cssH };
  }

  _imgToCanvas(ix, iy) {
    return {
      x: this.offsetX + ix * this.scale,
      y: this.offsetY + iy * this.scale,
    };
  }

  _canvasToImg(cx, cy) {
    return {
      x: (cx - this.offsetX) / this.scale,
      y: (cy - this.offsetY) / this.scale,
    };
  }

  _hitTest(cx, cy) {
    if (!this.image) return null;
    const tl = this._imgToCanvas(this.crop.x, this.crop.y);
    const br = this._imgToCanvas(
      this.crop.x + this.crop.size,
      this.crop.y + this.crop.size
    );
    const corners = [
      { id: "nw", x: tl.x, y: tl.y },
      { id: "ne", x: br.x, y: tl.y },
      { id: "sw", x: tl.x, y: br.y },
      { id: "se", x: br.x, y: br.y },
    ];
    for (const c of corners) {
      if (Math.hypot(cx - c.x, cy - c.y) <= HANDLE_RADIUS + 4) {
        return c.id;
      }
    }
    if (cx >= tl.x && cx <= br.x && cy >= tl.y && cy <= br.y) {
      return "move";
    }
    return null;
  }

  _cursorForHit(hit) {
    if (hit === "nw" || hit === "se") return "nwse-resize";
    if (hit === "ne" || hit === "sw") return "nesw-resize";
    if (hit === "move") return "move";
    return this.zoom > 1.01 ? "grab" : "default";
  }

  _bindEvents() {
    const canvas = this.canvas;
    canvas.addEventListener("contextmenu", (e) => e.preventDefault());

    const getLocal = (e) => {
      const rect = canvas.getBoundingClientRect();
      return { x: e.clientX - rect.left, y: e.clientY - rect.top };
    };

    canvas.addEventListener("pointerdown", (e) => {
      if (!this.image) return;
      const pt = getLocal(e);

      const wantPan = e.button === 1 || e.button === 2;
      const hit = wantPan ? null : this._hitTest(pt.x, pt.y);

      if (wantPan || (!hit && this.zoom > 1.01)) {
        e.preventDefault();
        canvas.setPointerCapture(e.pointerId);
        this._dragAction = "pan";
        this._dragStart = {
          ptX: pt.x,
          ptY: pt.y,
          panX: this.panX,
          panY: this.panY,
        };
        canvas.style.cursor = "grabbing";
        return;
      }

      if (!hit) return;
      canvas.setPointerCapture(e.pointerId);
      this._dragAction = hit;
      const imgPt = this._canvasToImg(pt.x, pt.y);
      this._dragStart = {
        imgX: imgPt.x,
        imgY: imgPt.y,
        crop: { ...this.crop },
      };
    });

    canvas.addEventListener("pointermove", (e) => {
      if (!this.image) return;
      const pt = getLocal(e);

      if (!this._dragAction) {
        canvas.style.cursor = this._cursorForHit(this._hitTest(pt.x, pt.y));
        return;
      }

      const start = this._dragStart;
      if (this._dragAction === "pan") {
        this.panX = start.panX + (pt.x - start.ptX);
        this.panY = start.panY + (pt.y - start.ptY);
        this.render();
        return;
      }

      const imgPt = this._canvasToImg(pt.x, pt.y);
      const minSide = Math.min(16, this.imgW, this.imgH);

      if (this._dragAction === "move") {
        const dx = imgPt.x - start.imgX;
        const dy = imgPt.y - start.imgY;
        this.crop.x = clamp(start.crop.x + dx, 0, this.imgW - start.crop.size);
        this.crop.y = clamp(start.crop.y + dy, 0, this.imgH - start.crop.size);
      } else {
        const c = start.crop;
        let anchorX, anchorY, dirX, dirY;
        if (this._dragAction === "se") {
          anchorX = c.x;
          anchorY = c.y;
          dirX = 1;
          dirY = 1;
        } else if (this._dragAction === "nw") {
          anchorX = c.x + c.size;
          anchorY = c.y + c.size;
          dirX = -1;
          dirY = -1;
        } else if (this._dragAction === "ne") {
          anchorX = c.x;
          anchorY = c.y + c.size;
          dirX = 1;
          dirY = -1;
        } else {
          // sw
          anchorX = c.x + c.size;
          anchorY = c.y;
          dirX = -1;
          dirY = 1;
        }

        const spanX = (imgPt.x - anchorX) * dirX;
        const spanY = (imgPt.y - anchorY) * dirY;
        const maxX = dirX > 0 ? this.imgW - anchorX : anchorX;
        const maxY = dirY > 0 ? this.imgH - anchorY : anchorY;
        const maxSide = Math.min(maxX, maxY);
        const side = clamp(Math.max(spanX, spanY), minSide, maxSide);

        this.crop.size = side;
        this.crop.x = dirX > 0 ? anchorX : anchorX - side;
        this.crop.y = dirY > 0 ? anchorY : anchorY - side;
      }

      this._notify();
      this.render();
    });

    const end = () => {
      this._dragAction = null;
      this._dragStart = null;
    };
    canvas.addEventListener("pointerup", end);
    canvas.addEventListener("pointercancel", end);

    canvas.addEventListener(
      "wheel",
      (e) => {
        if (!this.image) return;
        e.preventDefault();
        const pt = getLocal(e);
        const imgPt = this._canvasToImg(pt.x, pt.y);
        const nextZoom = clamp(this.zoom * Math.exp(-e.deltaY * 0.0015), 1, 8);
        if (Math.abs(nextZoom - this.zoom) < 1e-4) return;

        const cssW = canvas.clientWidth || 260;
        const cssH = canvas.clientHeight || 190;
        this.zoom = nextZoom;
        const nextScale = this.baseScale * this.zoom;
        const nextDrawW = this.imgW * nextScale;
        const nextDrawH = this.imgH * nextScale;
        this.panX = pt.x - imgPt.x * nextScale - (cssW - nextDrawW) * 0.5;
        this.panY = pt.y - imgPt.y * nextScale - (cssH - nextDrawH) * 0.5;
        this._notify();
        this.render();
      },
      { passive: false }
    );

    canvas.addEventListener("dblclick", () => {
      if (this.image) this.resetZoom();
    });

    this._resizeObserver = new ResizeObserver(() => this.render());
    this._resizeObserver.observe(canvas);
  }

  render() {
    const { cssW, cssH } = this._computeLayout();
    const ctx = this.ctx;
    ctx.clearRect(0, 0, cssW, cssH);

    if (!this.image) {
      ctx.fillStyle = "#141821";
      ctx.fillRect(0, 0, cssW, cssH);
      return;
    }

    // Draw full photo
    ctx.drawImage(this.image, this.offsetX, this.offsetY, this.drawW, this.drawH);

    const tl = this._imgToCanvas(this.crop.x, this.crop.y);
    const sidePx = this.crop.size * this.scale;

    // Darken region outside square crop
    ctx.save();
    ctx.fillStyle = "rgba(8, 10, 14, 0.62)";
    ctx.beginPath();
    ctx.rect(this.offsetX, this.offsetY, this.drawW, this.drawH);
    ctx.rect(tl.x, tl.y, sidePx, sidePx);
    ctx.fill("evenodd");
    ctx.restore();

    // Rule-of-thirds guides inside crop
    ctx.save();
    ctx.strokeStyle = "rgba(255, 255, 255, 0.25)";
    ctx.lineWidth = 1;
    for (let i = 1; i <= 2; i++) {
      const gx = tl.x + (sidePx * i) / 3;
      const gy = tl.y + (sidePx * i) / 3;
      ctx.beginPath();
      ctx.moveTo(gx, tl.y);
      ctx.lineTo(gx, tl.y + sidePx);
      ctx.moveTo(tl.x, gy);
      ctx.lineTo(tl.x + sidePx, gy);
      ctx.stroke();
    }

    // Border rectangle
    ctx.strokeStyle = "#4ea8ff";
    ctx.lineWidth = 2;
    ctx.strokeRect(tl.x, tl.y, sidePx, sidePx);

    // Corner resize handles
    const corners = [
      [tl.x, tl.y],
      [tl.x + sidePx, tl.y],
      [tl.x, tl.y + sidePx],
      [tl.x + sidePx, tl.y + sidePx],
    ];
    for (const [cx, cy] of corners) {
      ctx.beginPath();
      ctx.arc(cx, cy, 5, 0, Math.PI * 2);
      ctx.fillStyle = "#4ea8ff";
      ctx.fill();
      ctx.lineWidth = 1.5;
      ctx.strokeStyle = "#0e1218";
      ctx.stroke();
    }
    ctx.restore();
  }
}

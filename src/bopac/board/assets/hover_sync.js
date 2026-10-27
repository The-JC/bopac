/* Cross-figure hover sync for the trial-indexed plots.
 *
 * Hovering trial X on one `{"type":"run-fig"}` graph echoes the hover onto
 * every other one at the same X. The echo is a *synthetic mousemove* aimed at
 * the target's drag layer at trial X -- so Plotly runs its real native hover
 * pipeline and draws exactly what a genuine hover would, including the big
 * combined "every series at trial X" label on an `x unified` figure (the
 * stacked parameter panels, per-trial wall clock, ...). `Fx.hover` can't do
 * that -- it only ever labels one subplot / one curve.
 *
 * Wired as a clientside callback in run.py. Purely additive and wrapped in
 * try/catch: if the internals move, sync just stops and the plots keep working.
 */
window.dash_clientside = window.dash_clientside || {};

(function () {
    function plotDiv(id) {
        // Dash serialises a pattern id as JSON with the keys sorted.
        var el =
            document.getElementById('{"name":"' + id.name + '","type":"' + id.type + '"}') ||
            document.getElementById('{"type":"' + id.type + '","name":"' + id.name + '"}');
        if (!el) { return null; }
        return el.classList && el.classList.contains("js-plotly-plot")
            ? el
            : el.querySelector(".js-plotly-plot");
    }

    // Fire a real mouse event at (clientX, clientY) on `node`.
    function fire(node, type, x, y) {
        node.dispatchEvent(new MouseEvent(type, {
            bubbles: true, cancelable: true, view: window,
            clientX: x, clientY: y,
        }));
    }

    // Echo trial `xval` onto `gd` by synthesising a hover over its drag layer;
    // returns false if the geometry isn't ready (caller falls back to Fx.hover).
    function echoHover(gd, xval) {
        var fl = gd && gd._fullLayout;
        var xa = fl && fl.xaxis;
        if (!xa || typeof xa.l2p !== "function") { return false; }
        // the topmost cartesian drag rect -- an `x unified` hover started here
        // spans every subplot that shares this x-axis.
        var drag = gd.querySelector(".nsewdrag") || gd.querySelector(".draglayer .drag");
        if (!drag) { return false; }
        var r = drag.getBoundingClientRect();
        if (!r.width || !r.height) { return false; }
        var px = xa.l2p(xval);                         // pixels from the axis origin
        if (px == null || isNaN(px) || px < 0 || px > r.width) { return false; }
        fire(drag, "mousemove", r.left + px, r.top + r.height / 2);
        return true;
    }

    window.dash_clientside.bopac = {
        hoverSync: function (hoverDatas, ids) {
            try {
                var Plotly = window.Plotly;
                if (!Plotly || !ids || !ids.length) {
                    return window.dash_clientside.no_update;
                }
                var ctx = window.dash_clientside.callback_context;
                if (!ctx || !ctx.triggered || !ctx.triggered.length) {
                    return window.dash_clientside.no_update;
                }
                var src = JSON.parse(ctx.triggered[0].prop_id.split(".")[0]);
                var srcIdx = ids.findIndex(function (i) { return i.name === src.name; });
                var hd = srcIdx >= 0 ? hoverDatas[srcIdx] : null;
                var xval = hd && hd.points && hd.points.length ? hd.points[0].x : null;

                ids.forEach(function (id) {
                    if (id.name === src.name) { return; }
                    var gd = plotDiv(id);
                    if (!gd) { return; }
                    if (xval === null || xval === undefined) {
                        if (Plotly.Fx) { Plotly.Fx.unhover(gd); }
                        var d0 = gd.querySelector(".nsewdrag");
                        if (d0) { fire(d0, "mouseout", 0, 0); }
                        return;
                    }
                    if (!echoHover(gd, xval) && Plotly.Fx) {
                        Plotly.Fx.hover(gd, { xval: xval });   // best-effort fallback
                    }
                });
            } catch (e) { /* best-effort */ }
            return window.dash_clientside.no_update;
        }
    };
})();

/* "Copy to clipboard" modebar button on every Plotly chart in the board.
 *
 * Unlike hover_sync.js / tab_url.js (wired as explicit Dash clientside
 * callbacks against known pattern-matching ids), this one applies globally
 * to every `dcc.Graph` the app renders -- home page, run page, compare page,
 * present and future -- without each page having to opt in. `components.
 * graph()` is the one shared entry point, but its `id` is optional and often
 * a plain string, so there's no single pattern-matching selector a callback
 * could target; a polling reconciler over `.js-plotly-plot` (Plotly's own
 * marker class) covers all of them uniformly instead.
 *
 * `Plotly.react(gd, data, layout, newConfig)` does NOT rebuild the modebar
 * even when `modeBarButtonsToAdd` changes -- confirmed empirically: the
 * config on `gd._context` updates, but the rendered `.modebar-btn` elements
 * don't. `Plotly.newPlot` does rebuild it, but it's a full re-init (resets
 * zoom/pan/legend-toggle state), so a graph is only touched when its button
 * is *missing*: right after its first render, and again after a Dash re-render
 * (the compare page's ignore-outliers toggle, a picker or cross-filter
 * callback returning a new `figure`) has called `Plotly.react` with the
 * Python config and stripped it back out. Either way the chart was just
 * redrawn, so there is no user zoom / legend state to lose; a chart the user
 * is interacting with still has its button and is left alone.
 * `data-bopac-copy` counts the re-adds per element, capped, so a chart whose
 * modebar never takes the button can't be re-plotted forever.
 */
(function () {
    if (!(window.navigator && window.navigator.clipboard && window.ClipboardItem)) {
        return;  // no Clipboard API (old browser, or a non-secure context) -- skip silently
    }

    var DONE_ATTR = "data-bopac-copy";
    var MAX_ADDS = 200;
    var BUTTON_SELECTOR = '[data-title="Copy chart to clipboard"]';

    function toast(container, text, ok) {
        try {
            var el = document.createElement("div");
            el.textContent = text;
            el.style.cssText =
                "position:absolute;top:8px;right:8px;z-index:20;padding:4px 10px;" +
                "font-size:12px;border-radius:4px;pointer-events:none;" +
                "background:" + (ok ? "var(--tele-accent, #1c9aad)" : "#a33") + ";" +
                "color:#0d1014;opacity:0;transition:opacity .15s ease;";
            if (getComputedStyle(container).position === "static") {
                container.style.position = "relative";
            }
            container.appendChild(el);
            requestAnimationFrame(function () { el.style.opacity = "1"; });
            setTimeout(function () {
                el.style.opacity = "0";
                setTimeout(function () { el.remove(); }, 200);
            }, 1100);
        } catch (e) { /* best-effort -- a missing toast still leaves the copy itself working */ }
    }

    function copyButton(Plotly) {
        return {
            name: "bopacCopyToClipboard",
            title: "Copy chart to clipboard",
            icon: Plotly.Icons.disk,
            click: function (gd) {
                Plotly.toImage(gd, {
                    format: "png",
                    width: gd._fullLayout.width,
                    height: gd._fullLayout.height,
                }).then(function (url) {
                    return fetch(url);
                }).then(function (res) {
                    return res.blob();
                }).then(function (blob) {
                    return navigator.clipboard.write([new window.ClipboardItem({ "image/png": blob })]);
                }).then(function () {
                    toast(gd, "Copied", true);
                }).catch(function (err) {
                    console.error("bopac: copy chart to clipboard failed", err);
                    toast(gd, "Copy failed", false);
                });
            },
        };
    }

    function ensure(gd) {
        var Plotly = window.Plotly;
        if (!Plotly || !gd || !gd._fullLayout || gd.querySelector(BUTTON_SELECTOR)) { return; }
        var adds = parseInt(gd.getAttribute(DONE_ATTR) || "0", 10);
        if (adds >= MAX_ADDS) { return; }
        gd.setAttribute(DONE_ATTR, String(adds + 1));  // count first -- a failure still counts
        try {
            var others = (gd._context.modeBarButtonsToAdd || []).filter(function (b) {
                return !(b && b.name === "bopacCopyToClipboard");
            });
            var config = Object.assign({}, gd._context, {
                modeBarButtonsToAdd: others.concat([copyButton(Plotly)]),
            });
            Plotly.newPlot(gd, gd.data, gd.layout, config);
        } catch (e) { /* best-effort -- this chart just won't get the button */ }
    }

    setInterval(function () {
        document.querySelectorAll(".js-plotly-plot").forEach(ensure);
    }, 800);
})();

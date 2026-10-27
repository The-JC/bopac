/* New tab: while the form has unsaved changes (window.bopacUnsaved, set by the New page's
 * callback) a click on an in-app link asks before leaving -- Dash's page navigation never
 * reloads the page, so `beforeunload` alone does not catch it. */
document.addEventListener("click", function (e) {
    if (!window.bopacUnsaved || !e.target.closest || e.defaultPrevented) return;
    var a = e.target.closest("a[href]");
    if (!a || a.target === "_blank" || e.ctrlKey || e.metaKey || e.shiftKey) return;
    var href = a.getAttribute("href") || "";
    if (href.charAt(0) === "#" || href.indexOf("javascript:") === 0) return;
    if (window.confirm("This config has unsaved changes. Leave without saving?")) {
        window.bopacUnsaved = false;
        window.onbeforeunload = null;
    } else {
        e.preventDefault();
        e.stopPropagation();
    }
}, true);

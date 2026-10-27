/* Esc closes the open log viewer (Launch page) and nothing else: the key press is consumed in the
 * capture phase, so it neither reaches the page's own handlers nor -- where the browser lets a page
 * stop it -- leaves fullscreen / closes a kiosk window. */
document.addEventListener("keydown", function (e) {
    if (e.key !== "Escape") return;
    // dbc puts the id on the inner dialog; the visible state (`show`) is on the `.modal` wrapper
    var dialog = document.getElementById("launch-log-modal");
    var wrap = dialog && dialog.closest(".modal");
    if (!wrap || !wrap.classList.contains("show")) return;
    e.preventDefault();
    e.stopPropagation();
    try {
        window.dash_clientside.set_props("launch-log-modal", {is_open: false});
    } catch (err) { /* older Dash: the modal's own keyboard handling closes it */ }
}, true);

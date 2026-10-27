/* A click anywhere outside a table / dropdown tells the New tab (store `new-clickaway`) to
 * clear the tables' selected cell: DataTable keeps its active cell until another one is
 * clicked, which leaves a highlighted cell behind after you move on. */
document.addEventListener("mousedown", function (e) {
    if (!e.target.closest) return;
    if (e.target.closest(".dash-spreadsheet-container, .Select-menu-outer, .dash-dropdown, .modal")) return;
    try {
        if (window.dash_clientside && window.dash_clientside.set_props && document.querySelector("#new-params")) {
            window.dash_clientside.set_props("new-clickaway", {data: Date.now()});
        }
    } catch (err) { /* not on the New tab */ }
});

/* DataTable commits an edited cell on blur, which Safari does not fire reliably when the next
 * thing clicked is another cell (the edit is then lost; Enter / Tab are fine): blur the cell's
 * input ourselves, in the capture phase, before the click is handled. */
document.addEventListener("mousedown", function (e) {
    var a = document.activeElement;
    if (!a || a === e.target || a.tagName !== "INPUT" || !a.classList.contains("dash-cell-value")) return;
    if (!a.closest(".dash-spreadsheet-container")) return;
    a.blur();
}, true);

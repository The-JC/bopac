/* Mirror the active run-page tab into the URL's `?tab=` for bookmarking /
 * sharing / refresh-keeps-tab -- *without* going through `dcc.Location`.
 *
 * Writing `dcc.Location.search` from Python (even with `refresh=False`) makes
 * Dash's Pages router treat it as a navigation and re-invoke the page's
 * `layout()`, tearing down and remounting the whole run-detail subtree (a
 * fresh `dcc.Tabs`, a fresh `run-tab-content`, fresh Stores). Every tab click
 * then races its own resulting remount: switch once while the page is settled
 * and it works, switch again before the remount finishes and the click lands
 * on a component mid-replacement and is lost -- the page looks stuck on
 * whatever tab the remount last settled on.
 *
 * `history.replaceState` touches only the address bar; it never dispatches a
 * navigation event, so nothing in the Dash tree re-renders because of it.
 */
window.dash_clientside = window.dash_clientside || {};

(function () {
    window.dash_clientside.bopac = window.dash_clientside.bopac || {};

    window.dash_clientside.bopac.pushTabToUrl = function (tab) {
        try {
            if (!tab) { return window.dash_clientside.no_update; }
            var url = new URL(window.location.href);
            if (url.searchParams.get("tab") !== tab) {
                url.searchParams.set("tab", tab);
                window.history.replaceState(null, "", url.toString());
            }
        } catch (e) { /* best-effort -- the tab still works without this */ }
        return window.dash_clientside.no_update;
    };
})();

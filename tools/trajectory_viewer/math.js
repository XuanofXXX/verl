/* KaTeX assets are served locally; exported HTML embeds them for offline use. */
function renderTrajectoryMath(root) {
    if (!window.katex) return;
    root.querySelectorAll('.tex[data-tex]').forEach(element => {
        if (element.dataset.rendered) return;
        katex.render(element.dataset.tex, element, {
            displayMode: element.dataset.display === 'true',
            throwOnError: false,
            trust: false,
            strict: 'ignore',
            maxExpand: 1000,
            maxSize: 20
        });
        element.dataset.rendered = 'true';
    });
}
document.addEventListener('DOMContentLoaded', () => renderTrajectoryMath(document.body));

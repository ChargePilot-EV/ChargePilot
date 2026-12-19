(() => {
  const menu = document.querySelector('.menu-toggle');
  const drops = document.querySelectorAll('.navdrop');
  const collapse = () => menu.setAttribute('aria-expanded','false');
  menu.addEventListener('click', () => menu.setAttribute('aria-expanded', String(menu.getAttribute('aria-expanded') !== 'true')));
  document.addEventListener('click', e => {
    drops.forEach(d => { if (!d.contains(e.target)) d.open = false; });
    if (!e.target.closest('.mast')) collapse();
  });
  document.addEventListener('keydown', e => {
    if (e.key !== 'Escape') return;
    const open = document.querySelector('.navdrop[open]');
    if (open) { open.open = false; open.querySelector('summary').focus(); }
    else if (menu.getAttribute('aria-expanded') === 'true') { collapse(); menu.focus(); }
  });
})();

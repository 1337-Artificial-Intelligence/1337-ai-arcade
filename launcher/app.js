const MAX_GAMES = 6;

const CABINET_THEMES = [
  { accent: '#43f7ff', cabinet: '#272047', art: '#111c32' },
  { accent: '#ff5b9f', cabinet: '#3a1c39', art: '#24122d' },
  { accent: '#ffe66b', cabinet: '#3c3020', art: '#211b26' },
  { accent: '#9cff67', cabinet: '#23382e', art: '#111f22' },
  { accent: '#ff8c42', cabinet: '#3b2421', art: '#211419' },
  { accent: '#c084fc', cabinet: '#2e1f47', art: '#17122c' },
];

const gridEl = document.getElementById('games-grid');
const headlineCountEl = document.getElementById('headline-count');
const statusEl = document.getElementById('status-tag');

const modalEl = document.getElementById('game-modal');
const modalCloseBtn = document.getElementById('modal-close');
const modalBackTopBtn = document.getElementById('modal-back-top');
const modalBackBtn = document.getElementById('modal-back-btn');
const modalMediaEl = document.getElementById('modal-media');
const modalStickerEl = document.getElementById('modal-sticker');
const modalEyebrowEl = document.getElementById('modal-eyebrow');
const modalTitleEl = document.getElementById('modal-title');
const modalDetailedDescEl = document.getElementById('modal-detailed-desc');
const modalHowToPlayEl = document.getElementById('modal-how-to-play');
const modalPlayBtn = document.getElementById('modal-play-btn');

let lastFocusedCabinet = null;

/**
 * Generates deterministic dark-CRT pixel-art SVG when no local image is available.
 */
function createFallbackArtSVG(title, index) {
  const theme = CABINET_THEMES[index % CABINET_THEMES.length];
  const initials = (title || 'AI')
    .split(/\s+/)
    .slice(0, 2)
    .map((w) => w[0] || '')
    .join('')
    .toUpperCase();

  const svgNS = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(svgNS, 'svg');
  svg.setAttribute('viewBox', '0 0 120 80');
  svg.setAttribute('preserveAspectRatio', 'xMidYMid slice');
  svg.setAttribute('shape-rendering', 'crispEdges');
  svg.innerHTML = `
    <rect width="120" height="80" fill="${theme.art}" />
    <g fill="${theme.accent}" fill-opacity="0.22">
      <rect x="8" y="8" width="4" height="4" />
      <rect x="16" y="12" width="4" height="4" />
      <rect x="100" y="10" width="4" height="4" />
      <rect x="108" y="14" width="4" height="4" />
      <rect x="12" y="64" width="4" height="4" />
      <rect x="104" y="64" width="4" height="4" />
    </g>
    <rect x="34" y="18" width="52" height="36" fill="${theme.accent}" />
    <rect x="36" y="20" width="48" height="32" fill="${theme.art}" />
    <text x="60" y="42" text-anchor="middle" font-family="Press Start 2P, monospace" font-size="14" fill="${theme.accent}"></text>
  `;
  svg.querySelector('text').textContent = initials || 'AI';
  return svg;
}

/**
 * Renders either the local game image or the CRT pixel-art fallback.
 */
function renderMediaElement(container, game, index) {
  container.innerHTML = '';
  const imagePath = typeof game.image === 'string' ? game.image.trim() : '';

  if (!imagePath) {
    container.appendChild(createFallbackArtSVG(game.title, index));
    return;
  }

  const img = document.createElement('img');
  img.className = 'screen-art';
  img.src = imagePath;
  img.alt = `${game.title} cover art`;
  img.loading = 'eager';
  img.addEventListener('error', () => {
    container.innerHTML = '';
    container.appendChild(createFallbackArtSVG(game.title, index));
  });
  container.appendChild(img);
}

/**
 * Normalizes a developer-provided game JSON object.
 */
function normalizeGame(raw, idx) {
  if (!raw || typeof raw !== 'object') return null;

  const title = String(raw.title || `Untitled Game ${idx + 1}`).trim();
  const shortDescription = String(
    raw.shortDescription || 'Step up and test your skills against a 1337AI opponent.'
  ).trim();
  const detailedDescription = String(
    raw.detailedDescription || shortDescription
  ).trim();

  let howToPlay = [];
  if (Array.isArray(raw.howToPlay)) {
    howToPlay = raw.howToPlay.map((step) => String(step).trim()).filter(Boolean);
  } else if (typeof raw.howToPlay === 'string' && raw.howToPlay.trim()) {
    howToPlay = raw.howToPlay
      .split(/\r?\n/)
      .map((line) => line.replace(/^\d+[\).\s-]+/, '').trim())
      .filter(Boolean);
  }
  if (howToPlay.length === 0) {
    howToPlay = ['Click "INSERT COIN & PLAY" below to launch the match against the AI.'];
  }

  return {
    title,
    shortDescription,
    detailedDescription,
    howToPlay,
    gameUrl: typeof raw.gameUrl === 'string' ? raw.gameUrl.trim() : '',
    image: typeof raw.image === 'string' ? raw.image.trim() : '',
    author: typeof raw.author === 'string' ? raw.author.trim() : '1337AI Member',
    aiType: typeof raw.aiType === 'string' ? raw.aiType.trim() : 'AI Opponent',
    genre: typeof raw.genre === 'string' ? raw.genre.trim() : 'ARCADE',
    order: typeof raw.order === 'number' ? raw.order : 999,
  };
}

/**
 * Loads game JSON objects via /api/games (server.py) or games/index.json fallback.
 */
async function loadGames() {
  try {
    const apiRes = await fetch('/api/games', { cache: 'no-store' });
    if (apiRes.ok) {
      const payload = await apiRes.json();
      const list = Array.isArray(payload) ? payload : payload.games || [];
      return list.map(normalizeGame).filter(Boolean);
    }
  } catch {
    // Fall back to static manifest if server.py API is unavailable
  }

  const indexRes = await fetch('games/index.json', { cache: 'no-store' });
  if (!indexRes.ok) {
    throw new Error('Could not load /api/games or games/index.json');
  }
  const data = await indexRes.json();
  const files = Array.isArray(data) ? data : data.games || [];

  const loaded = await Promise.all(
    files.map(async (file) => {
      const path = file.startsWith('games/') ? file : `games/${file}`;
      const res = await fetch(path, { cache: 'no-store' });
      if (!res.ok) return null;
      return res.json();
    })
  );
  return loaded.map(normalizeGame).filter(Boolean);
}

/**
 * Builds an Arcade-Arena cabinet card for a game.
 */
function createCabinet(game, index) {
  const theme = CABINET_THEMES[index % CABINET_THEMES.length];

  const cabinet = document.createElement('button');
  cabinet.type = 'button';
  cabinet.className = 'cabinet';
  cabinet.style.setProperty('--accent', theme.accent);
  cabinet.style.setProperty('--cabinet', theme.cabinet);
  cabinet.style.setProperty('--art', theme.art);
  cabinet.setAttribute(
    'aria-label',
    `${game.title}. Hover to preview description, click to view details and play.`
  );

  // Top LED header
  const top = document.createElement('div');
  top.className = 'cabinet-top';
  top.innerHTML = `<span>PLAYER 0${index + 1}</span><span class="leds">&#9679; &#9679; &#9679;</span>`;

  // Marquee banner
  const marquee = document.createElement('div');
  marquee.className = 'marquee';
  marquee.textContent = game.title.toUpperCase();

  // CRT Screen Wrap
  const screenWrap = document.createElement('div');
  screenWrap.className = 'screen-wrap';

  const screen = document.createElement('div');
  screen.className = 'screen';

  const mediaHolder = document.createElement('div');
  mediaHolder.className = 'screen-art';
  renderMediaElement(mediaHolder, game, index);

  const screenName = document.createElement('span');
  screenName.className = 'screen-name';
  screenName.textContent = game.genre.toUpperCase();

  const preview = document.createElement('div');
  preview.className = 'preview';

  const previewText = document.createElement('p');
  previewText.textContent = game.shortDescription;

  const previewBtn = document.createElement('span');
  previewBtn.className = 'play-link';
  previewBtn.textContent = '\u25a3 HOW TO PLAY';

  preview.append(previewText, previewBtn);
  screen.append(mediaHolder, screenName, preview);
  screenWrap.appendChild(screen);

  // Arcade Joystick + Buttons + Speaker
  const controls = document.createElement('div');
  controls.className = 'controls';
  controls.setAttribute('aria-hidden', 'true');
  controls.innerHTML = `
    <span class="joystick"></span>
    <span class="arcade-button"></span>
    <span class="arcade-button btn-yellow"></span>
    <span class="speaker"></span>
  `;

  const foot = document.createElement('div');
  foot.className = 'cabinet-foot';

  cabinet.append(top, marquee, screenWrap, controls, foot);
  cabinet.addEventListener('click', () => openModal(game, index, cabinet));
  return cabinet;
}

function openModal(game, index, triggerEl) {
  lastFocusedCabinet = triggerEl || document.activeElement;

  renderMediaElement(modalMediaEl, game, index);
  modalStickerEl.innerHTML = 'VS AI<br />ARCADE';
  modalEyebrowEl.textContent = `\u2726 ${game.aiType.toUpperCase()} \u2022 BY ${game.author.toUpperCase()} \u2726`;
  modalTitleEl.textContent = game.title.toUpperCase();
  modalDetailedDescEl.textContent = game.detailedDescription;

  modalHowToPlayEl.innerHTML = '';
  game.howToPlay.forEach((step) => {
    const li = document.createElement('li');
    li.textContent = step;
    modalHowToPlayEl.appendChild(li);
  });

  if (game.gameUrl) {
    modalPlayBtn.href = game.gameUrl;
    modalPlayBtn.classList.remove('is-disabled');
    modalPlayBtn.removeAttribute('aria-disabled');
  } else {
    modalPlayBtn.href = '#';
    modalPlayBtn.classList.add('is-disabled');
    modalPlayBtn.setAttribute('aria-disabled', 'true');
  }

  modalEl.hidden = false;
  modalCloseBtn.focus();
}

function closeModal() {
  if (modalEl.hidden) return;
  modalEl.hidden = true;
  if (lastFocusedCabinet && typeof lastFocusedCabinet.focus === 'function') {
    lastFocusedCabinet.focus();
  }
}

modalCloseBtn.addEventListener('click', closeModal);
modalBackTopBtn.addEventListener('click', closeModal);
modalBackBtn.addEventListener('click', closeModal);
modalEl.addEventListener('click', (event) => {
  if (event.target === modalEl) {
    closeModal();
  }
});
document.addEventListener('keydown', (event) => {
  if (event.key === 'Escape') {
    closeModal();
  }
});

async function init() {
  try {
    const games = await loadGames();
    games.sort((a, b) => a.order - b.order || a.title.localeCompare(b.title));

    const visibleGames = games.slice(0, MAX_GAMES);
    gridEl.innerHTML = '';
    gridEl.dataset.count = String(visibleGames.length);
    headlineCountEl.innerHTML = `${visibleGames.length} ${visibleGames.length === 1 ? 'GAME' : 'GAMES'}<br />1 HIGH SCORE`;

    if (visibleGames.length === 0) {
      gridEl.innerHTML = '<div class="loading">NO GAME JSON FILES FOUND IN GAMES/</div>';
      statusEl.textContent = 'AWAITING GAMES';
      return;
    }

    visibleGames.forEach((game, idx) => {
      gridEl.appendChild(createCabinet(game, idx));
    });

    statusEl.textContent =
      games.length > MAX_GAMES ? `SHOWING ${MAX_GAMES}/${games.length}` : 'EST. 1337';
  } catch (err) {
    console.error(err);
    gridEl.dataset.count = '0';
    gridEl.innerHTML =
      '<div class="loading">ARCADE CONNECTION LOST — RUN PYTHON SERVER.PY</div>';
    statusEl.textContent = 'OFFLINE';
  }
}

init();

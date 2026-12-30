'use strict';

const LOAD_MILESTONES = {
  prebuilt: ['Prebuilt model', '#6d54ba'],
  editor_usable: ['Editor usable', '#00818a'],
  run_ready: ['Run ready', '#a65314'],
  first_model: ['First run model', '#2774cd'],
};
const LOAD_KINDS = {
  page: '#3277b9',
  monaco: '#008179',
  worker: '#8655bc',
  wasm: '#b57019',
  data: '#bb577d',
  other: '#64748b',
};

let editorRecords = [];
let editorLoad;

async function showEditorLoad() {
  const panel = qs('editor-load-results');
  const week = qs('load-week');
  const {records, branchRoot} = state;
  const entries =
      records.map(({entry}) => entry).filter(entry => entry.editor_load_path);
  if (!entries.length) {
    panel.hidden = true;
    setText(
        'editor-load-status',
        state.index ? 'No editor load runs in the loaded runs.' : 'Loading...');
    return;
  }
  if (editorLoad?.records !== records) {
    const results = Promise.all(entries.map(
        async entry => ({
          entry,
          result: await fetchJson(`${branchRoot}/${entry.editor_load_path}`),
        })));
    editorLoad = {records, results};
    panel.hidden = true;
    setText('editor-load-status', 'Loading editor runs...');
  }
  try {
    const results = await editorLoad.results;
    if (state.records !== records || currentTab() !== 'load') return;
    editorRecords = results;
  } catch (error) {
    if (state.records !== records || currentTab() !== 'load') return;
    setText(
        'editor-load-status',
        `Unable to load editor results. ${error.message}`);
    return;
  }
  panel.hidden = false;
  const selectedWeek = week.value;
  week.replaceChildren(...editorRecords.slice().reverse().map(
      ({entry}) => new Option(runLabel(entry), entry.run_id)));
  if (editorRecords.some(({entry}) => entry.run_id === selectedWeek)) {
    week.value = selectedWeek;
  }
  setText('editor-load-status', `${editorRecords.length} editor runs loaded.`);
  renderEditorTrends();
  renderWasmCost();
  renderEditorWaterfall();
}

function selectedLoadCell({result}) {
  const visit = qs('load-visit').value;
  const runtime = qs('load-runtime').value;
  const network = qs('load-network').value;
  return result.cells.find(
      cell => cell.visit === visit && cell.runtime === runtime &&
          cell.network === network);
}

function renderEditorTrends() {
  const cells = editorRecords.map(selectedLoadCell);
  const categories = editorRecords.map(({entry}) => runLabel(entry));
  const series = (names, value) =>
      Object.entries(names)
          .map(([key, [name, color]]) => ({
                 name,
                 color,
                 animation: false,
                 data: cells.map(cell => value(cell, key)),
               }))
          .filter(line => line.data.some(point => point != null));
  const kinds = Object.fromEntries(
      Object.entries(LOAD_KINDS).map(([kind, color]) => [kind, [kind, color]]));
  const config = {
    scale: 'linear',
    subtitle: 'Medians per run',
    valueDecimals: 1,
  };
  renderHighchartsChart(
      {
        ...config,
        element: 'load-milestones-chart',
        title: 'Startup milestones',
        unit: 'Milliseconds',
        valueSuffix: ' ms',
      },
      {
        categories,
        series: series(
            LOAD_MILESTONES, (cell, key) => cell?.milestones[key]?.ms.median),
      });
  renderHighchartsChart(
      {
        ...config,
        element: 'load-bytes-chart',
        title: 'Transfer before Run ready',
        softMax: 1,
        unit: 'KB',
        valueSuffix: ' KB',
      },
      {
        categories,
        series: series(
            kinds,
            (cell, kind) => {
              const median = cell?.milestones.run_ready.bytes[kind].median;
              return median == null ? null : median / 1024;
            }),
      });
}

function renderWasmCost() {
  const padBytes =
      editorRecords.findLast(({result}) => result.wasm_pad_bytes > 0)
          ?.result.wasm_pad_bytes;
  qs('load-wasm-cost-chart').hidden = !padBytes;
  if (!padBytes) return;

  const pairs = editorRecords.map(({result}) => {
    if (result.wasm_pad_bytes !== padBytes) return [];
    return ['plain', 'plain-padded'].map(
        visit => result.cells.find(
            cell => cell.runtime === 'alpha' && cell.network === 'Fast 4G' &&
                cell.visit === visit));
  });
  const series = ['run_ready', 'first_model'].map(key => {
    const [name, color] = LOAD_MILESTONES[key];
    return {
      name,
      color,
      animation: false,
      data: pairs.map(
          ([plain, padded]) => plain && padded ?
              padded.milestones[key].ms.median -
                  plain.milestones[key].ms.median :
              null),
    };
  });
  renderHighchartsChart(
      {
        element: 'load-wasm-cost-chart',
        title: `Cost of ${padBytes / 1024} KB of manifold.wasm`,
        subtitle: 'Fast 4G, padded median minus unpadded median',
        unit: 'Milliseconds',
        scale: 'linear',
        zeroBaseline: false,
        valueDecimals: 1,
        valueSuffix: ' ms',
      },
      {categories: editorRecords.map(({entry}) => runLabel(entry)), series});
}

function renderEditorWaterfall() {
  const runId = qs('load-week').value;
  const record = editorRecords.find(({entry}) => entry.run_id === runId);
  const cell = record && selectedLoadCell(record);
  if (!cell) {
    setText('load-run-details', 'No downloads for this selection.');
    qs('load-waterfall').replaceChildren();
    return;
  }

  const {requests, number} = cell.median_run;
  const {metadata, repeats} = record.result;
  setText(
      'load-run-details',
      `${metadata.browser}, ManifoldCAD ${cell.runtime_version}, ` +
          `run ${number} of ${repeats}, ${requests.length} requests`);
  const seconds = ms => Math.max(0, ms) / 1000;
  const marks =
      Object.entries(LOAD_MILESTONES)
          .filter(([key]) => cell.milestones[key])
          .map(([key, [name, color]]) => ({
                 key,
                 name,
                 color,
                 value: seconds(cell.milestones[key].ms.samples[number - 1]),
               }));
  const end = Math.max(
      ...requests.map(request => seconds(request.end_ms)),
      ...marks.map(mark => mark.value));
  Highcharts.chart({
    chart: {
      renderTo: 'load-waterfall',
      type: 'xrange',
      height: 420,
      scrollablePlotArea: {minHeight: 100 + 18 * requests.length},
    },
    title: {
      text: requests.length ? null : 'No startup requests reached the server.',
    },
    subtitle: {
      text: marks
                .map(
                    ({name, color, value}) => `<span style="color:${color}">${
                        name} ${value.toFixed(2)} s</span>`)
                .join(' | '),
    },
    legend: {enabled: false},
    xAxis: {
      min: 0,
      max: Math.ceil(end),
      tickInterval: Math.max(1, Math.ceil(end / 8)),
      opposite: true,
      labels: {format: '{value} s'},
      plotLines: marks.map(({key, color, value}) => ({
                             value,
                             color,
                             width: key === 'run_ready' ? 2 : 1,
                             dashStyle: key === 'run_ready' ? 'Dot' : 'Dash',
                             zIndex: 5,
                           })),
    },
    yAxis: {
      categories: requests.map(request => request.path.split('/').at(-1)),
      reversed: true,
      title: {text: null},
      labels: {style: {width: '200px'}},
    },
    tooltip: {
      headerFormat: '',
      pointFormatter() {
        const request = requests[this.y];
        const status =
            request.status == null ? 'No response' : `HTTP ${request.status}`;
        return `${request.path}<br/>${request.kind}, ${status}, ` +
            `${(request.bytes / 1024).toFixed(1)} KB` +
            (request.complete ? '' : ', canceled') + '<br/>' +
            `${Math.round(request.start_ms)}-${Math.round(request.end_ms)} ms`;
      },
    },
    series: [{
      animation: false,
      pointWidth: 12,
      minPointLength: 1,
      data: requests.map((request, y) => {
        const x = seconds(request.start_ms);
        const x2 = seconds(request.end_ms);
        const first = seconds(request.first_byte_ms ?? request.end_ms);
        const color = LOAD_KINDS[request.kind];
        return {
          x,
          x2,
          y,
          color,
          className: request.complete ? undefined : 'load-canceled',
          partialFill: {
            amount: x2 > x ? (first - x) / (x2 - x) : 0,
            fill: Highcharts.color(color).brighten(0.35).get(),
          },
        };
      }),
    }],
  });
}

function initEditorLoad() {
  for (const id of ['load-visit', 'load-runtime', 'load-network']) {
    qs(id).addEventListener('change', () => {
      renderEditorTrends();
      renderEditorWaterfall();
    });
  }
  qs('load-week').addEventListener('change', renderEditorWaterfall);
}

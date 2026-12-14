// Unit tests for js/search.js's matching, ranking and markup, in node:
//   node --test 'test/js/*.test.js'
// The cases are the ones a review found broken: a title match ranked below
// passing mentions, a translation pair taking two slots, markup in a result.
'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const { prepare, rank, excerpt, mark, resultHtml } = require('../../js/search.js');

const post = (title, extra = {}) => ({ title, url: '/' + title.toLowerCase().replace(/\W+/g, '-') + '.html',
  date: 'January 1, 2026', lang: 'ko', translation: null, category: 'Paper Reviews, Language Models',
  tags: '', content: '', ...extra });

const titles = (results) => results.map((r) => r.doc.post.title);

test('a title match outranks newer posts that only mention the word', () => {
  const docs = prepare([
    post('DSPy', { content: 'compared with Llama once' }),
    post('ReWOO', { content: 'llama llama' }),
    post('The Llama 3 Herd of Models', { content: 'Llama 3 is …' }),
  ]);
  assert.deepEqual(titles(rank(docs, ['llama'], 'ko')).slice(0, 1), ['The Llama 3 Herd of Models']);
});

test('every word must be in the post, in any field', () => {
  const docs = prepare([post('Mixtral', { tags: 'Mixture of Experts', content: '라우팅' }), post('Other', { content: '라우팅' })]);
  assert.deepEqual(titles(rank(docs, ['experts', '라우팅'], 'ko')), ['Mixtral']);
  assert.deepEqual(rank(docs, ['absent'], 'ko'), []);
});

test('ties go to the newer post (index order)', () => {
  const docs = prepare([post('Newer', { content: 'rag' }), post('Older', { content: 'rag' })]);
  assert.deepEqual(titles(rank(docs, ['rag'], 'ko')), ['Newer', 'Older']);
});

test('a translation pair counts once, as the post in the site language', () => {
  const docs = prepare([
    post('데이터에 맥락을', { translation: 'ai-ready', content: 'semantic layer' }),
    post('Writing Context', { lang: 'en', translation: 'ai-ready', content: 'semantic layer semantic layer' }),
  ]);
  const results = rank(docs, ['semantic', 'layer'], 'ko');
  assert.deepEqual(titles(results), ['데이터에 맥락을']);
  // At the better score of the two (the twin's here), so the pair is not ranked down.
  const twinAlone = rank(prepare([docs[1].post]), ['semantic', 'layer'], 'ko')[0].score;
  assert.equal(results[0].score, twinAlone);
});

test('the site-language post wins its pair whichever comes first in the index', () => {
  const docs = prepare([
    post('English twin', { lang: 'en', translation: 'p', content: 'agent' }),
    post('한국어 원문', { translation: 'p', content: 'agent' }),
  ]);
  assert.deepEqual(titles(rank(docs, ['agent'], 'ko')), ['한국어 원문']);
});

test('the twin shows when only it matches', () => {
  const docs = prepare([
    post('한국어 원문', { translation: 'p' }),
    post('English twin', { lang: 'en', translation: 'p', content: 'harness' }),
  ]);
  assert.deepEqual(titles(rank(docs, ['harness'], 'ko')), ['English twin']);
});

test('the date is not searched', () => {
  assert.deepEqual(rank(prepare([post('A', { date: 'October 7, 2025' })]), ['2025'], 'ko'), []);
});

test('marks are escaped, merged, and the only tags added', () => {
  assert.equal(mark('<think> & gpt-4', ['<think>', 'gpt', 'gpt-4']), '<mark>&lt;think&gt;</mark> &amp; <mark>gpt-4</mark>');
  const html = resultHtml(post('<img src=x onerror=alert(1)>', { url: '/a".html', lang: 'ko"' }), ['img']);
  assert.ok(!/<img/.test(html));
  assert.ok(html.includes('href="/a&quot;.html"') && html.includes('lang="ko&quot;"'));
});

test('the excerpt is cut around the match, not at the top', () => {
  const text = 'x '.repeat(400) + 'the needle is here ' + 'y '.repeat(400);
  const cut = excerpt(text, ['needle']);
  assert.ok(cut.startsWith('…') && cut.endsWith('…'));
  assert.ok(cut.includes('<mark>needle</mark>'));
});

test('a hyphenated query finds the tag and category it spells', () => {
  // Tags are indexed with spaces (search.json) but written with hyphens, as in
  // their URLs and the /tags/ anchors.
  const docs = prepare([
    post('Mistral 7B', { tags: 'Grouped Query Attention', category: 'Paper Reviews, Agentic AI' }),
    post('Other', { content: 'unrelated' }),
  ]);
  assert.deepEqual(titles(rank(docs, ['grouped-query-attention'], 'ko')), ['Mistral 7B']);
  assert.deepEqual(titles(rank(docs, ['agentic-ai'], 'ko')), ['Mistral 7B']);
  const html = resultHtml(docs[0].post, ['grouped-query-attention']);
  assert.match(html, /<mark>Grouped Query Attention<\/mark>/);
});

test('a multi-word excerpt shows the passage holding every word', () => {
  const text = 'coding ' + 'x '.repeat(200) + 'vibe coding here';
  assert.match(excerpt(text, ['vibe', 'coding']), /<mark>vibe<\/mark> <mark>coding<\/mark>/);
});

test('a paper post is found, and shown, by its Korean title (subtitle)', () => {
  const docs = prepare([
    post('Other', { content: '기술 보고서' }),
    post('DeepSeek-V3 Technical Report', { subtitle: 'DeepSeek-V3 기술 보고서', content: 'MoE 모델' }),
  ]);
  assert.deepEqual(titles(rank(docs, ['deepseek-v3', '기술', '보고서'], 'ko')), ['DeepSeek-V3 Technical Report']);
  // At title weight, so it beats a newer post that only mentions the words.
  assert.deepEqual(titles(rank(docs, ['보고서'], 'ko')), ['DeepSeek-V3 Technical Report', 'Other']);
  const html = resultHtml(docs[1].post, ['보고서']);
  assert.match(html, /<p class="result-subtitle" lang="ko">DeepSeek-V3 기술 <mark>보고서<\/mark><\/p>/);
  // A title and subtitle that both hold the word score it once.
  const both = prepare([post('Llama 2', { subtitle: 'Llama 2: 파운데이션 모델' })]);
  const titleOnly = prepare([post('Llama 2')]);
  assert.equal(rank(both, ['llama'], 'ko')[0].score, rank(titleOnly, ['llama'], 'ko')[0].score);
  // No subtitle (null in search.json): no empty line.
  assert.ok(!resultHtml(post('A', { subtitle: null }), ['a']).includes('result-subtitle'));
});

test('a one-character word or short number matches only as a word of its own', () => {
  const docs = prepare([
    post('The Llama 3 Herd of Models', { content: 'Llama-3 405B' }),
    post('Mistral 7B', { content: 'beats Llama 2 13B on every benchmark' }),
    post('Gemma', { content: '3세대 모델' }),
  ]);
  assert.deepEqual(titles(rank(docs, ['llama', '3'], 'ko')), ['The Llama 3 Herd of Models']);
  assert.deepEqual(titles(rank(docs, ['3'], 'ko')), ['The Llama 3 Herd of Models', 'Gemma']);
  assert.deepEqual(rank(docs, ['13'], 'ko'), []);
  assert.deepEqual(titles(rank(prepare([post('A', { content: 'on 13 benchmarks' })]), ['13'], 'ko')), ['A']);
  assert.equal(mark('Llama 2 13B and Llama 3', ['3']), 'Llama 2 13B and Llama <mark>3</mark>');
  assert.equal(mark('Llama-3, llama3', ['3']), 'Llama-<mark>3</mark>, llama3');
  // Longer words still match inside others.
  assert.deepEqual(titles(rank(docs, ['13b'], 'ko')), ['Mistral 7B']);
  assert.equal(rank(docs, ['lla'], 'ko').length, 2);
});

/** Console adapter requests and refusal of unsafe or incomplete tool decisions. */
import assert from 'node:assert/strict'
import { test } from 'node:test'
import { apply } from '../sys2.js'

function fixture(t) {
  let adapter
  const requests = []
  const responses = []
  const ctx = {
    effect: install => install(),
    llm: { registerAdapter: (providers, value) => { assert.deepEqual(providers, ['sys-2']); adapter = value } },
    systemPrompt: { section() {} },
  }
  apply(ctx, { endpoint: 'https://example.invalid/3dvlm', timeoutMs: 10000 })
  t.mock.method(globalThis, 'fetch', async (url, init) => {
    assert.equal(url, 'https://example.invalid/3dvlm/generate')
    assert.equal(init.headers.authorization, undefined)
    requests.push(JSON.parse(init.body))
    return Response.json(responses.shift())
  })
  const run = async (reply, options = {}) => {
    responses.push({ complete: true, ...reply })
    const stream = adapter.stream({ provider: 'sys-2', model: 'sys-2',
      messages: [{ role: 'user', content: [{ type: 'text', text: 'Report status' }] }],
      tools: [{ name: 'world_status', parameters: { type: 'object' } }], ...options })
    return Array.fromAsync(stream)
  }
  return { requests, run }
}

test('long tool descriptions and history reach Sys-2 in order with the user request intact', async t => {
  const { run, requests } = fixture(t)
  const system = 'x'.repeat(31991) + '🚗'.repeat(18000)
  const result = await run({ text: '{"answer":"Ready"}' }, { system })
  const [request] = requests
  assert.ok(request.messages.every(m => m.role === 'user' && m.text.length <= 32000 && m.text.isWellFormed()))
  const text = request.messages.map(m => m.text).join('')
  assert.ok(text.startsWith('system: ' + system))
  assert.match(text, /world_status.*\n\nuser: Report status$/)
  assert.equal(result.find(c => c.type === 'block-end').block.text, 'Ready')
  assert.equal(result.at(-1).reason.kind, 'stop')
})

test('malformed, truncated, multiple or unlisted decisions never produce tool calls', async t => {
  const { run } = fixture(t)
  const text = '{"tool":"Execute","arguments":{"planStep":1}}'
  const tools = [{ name: 'Execute' }, { name: 'Exit' }]
  for (const bad of [{ text: text.slice(0, -1) }, { text, complete: false }, { text, cancelled: true },
    { text, output_limit_reached: true }, { text: '[' + text + ',' + text + ']' },
    { text: '{"tool":"Execute","arguments":[]}' }, { text: '{"tool":"bash","arguments":{}}' },
    { text: '{"answer":"done"}' }, { text: '{"tool":"Execute","arguments":{},"answer":"done"}' }]) {
    await assert.rejects(run(bad, { tools }), { code: 'MALFORMED_RESPONSE' })
  }
})

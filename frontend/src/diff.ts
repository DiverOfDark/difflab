/** A line diff for showing what a write changed: the longest common subsequence, then the runs either side of it. */
export interface DiffLine {
  kind: ' ' | '+' | '-'
  text: string
}

export function diff(before: string, after: string, context = 2): DiffLine[] {
  const a = before.split('\n')
  const b = after.split('\n')
  const n = a.length
  const m = b.length
  const table: number[][] = Array.from({ length: n + 1 }, () => new Array<number>(m + 1).fill(0))
  for (let i = n - 1; i >= 0; i--)
    for (let j = m - 1; j >= 0; j--) table[i][j] = a[i] === b[j] ? table[i + 1][j + 1] + 1 : Math.max(table[i + 1][j], table[i][j + 1])
  const all: DiffLine[] = []
  let i = 0
  let j = 0
  while (i < n && j < m) {
    if (a[i] === b[j]) {
      all.push({ kind: ' ', text: a[i] })
      i++
      j++
    } else if (table[i + 1][j] >= table[i][j + 1]) all.push({ kind: '-', text: a[i++] })
    else all.push({ kind: '+', text: b[j++] })
  }
  while (i < n) all.push({ kind: '-', text: a[i++] })
  while (j < m) all.push({ kind: '+', text: b[j++] })
  const keep = all.map((line, at) => line.kind !== ' ' || all.slice(Math.max(0, at - context), at + context + 1).some((l) => l.kind !== ' '))
  const out: DiffLine[] = []
  all.forEach((line, at) => {
    if (keep[at]) out.push(line)
    else if (out.at(-1)?.text !== '…') out.push({ kind: ' ', text: '…' })
  })
  return out
}

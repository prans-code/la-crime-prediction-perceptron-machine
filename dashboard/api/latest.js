// Vercel serverless function: the newest LAPD crime records, straight from the city's open data.
// GET /api/latest -> { newest_report, complete_through, days: [{ d, n, complete }], top: [{ name, n }], against: {...} }
// Counts only; no individual records leave this function. The weekly retraining stays in the
// scheduled GitHub Action (pipeline/live_update.py).
'use strict';
const BASE = 'https://data.lacity.org/resource/k7nn-b2ep.json';   // LAPD NIBRS offences, same as pipeline/open_data.py
const DAYS = 35;

async function soql(params) {
  const r = await fetch(BASE + '?' + new URLSearchParams(params), { headers: { 'User-Agent': 'la-crime-dashboard/1.0' } });
  if (!r.ok) throw new Error('LA open data returned HTTP ' + r.status);
  return r.json();
}
const day = (s) => String(s).slice(0, 10);
const tidy = (s) => {                       // "459.5(A) - PC - M - Petty Theft - Shoplifting - 23C" -> "Petty Theft - Shoplifting"
  const parts = String(s || '').split(' - ').map((x) => x.trim());
  const keep = (parts.length > 4 ? parts.slice(3, -1) : parts).filter((x) => !/^[A-Z]{2,5}$/.test(x));   // drop codes such as "GTA"
  return keep.join(' – ').replace(/^[A-Z]{2,5}-\s*/, '') || 'Other';
};

module.exports = async (req, res) => {
  try {
    const [newest] = await soql({ $select: 'max(date_rptd) as last_rptd, max(date_occ) as last_occ' });
    const end = new Date(day(newest.last_occ) + 'T00:00:00Z'), start = new Date(end.getTime() - (DAYS - 1) * 864e5);
    const rows = await soql({ $select: 'date_trunc_ymd(date_occ) as d, count(*) as n', $where: `date_occ >= '${day(start.toISOString())}'`, $group: 'd', $order: 'd' });
    const days = rows.map((r) => ({ d: day(r.d), n: +r.n }));
    // Recent days fill in over the following weeks; call a day complete if it has at least
    // 70% of the typical (median) count of the days before it.
    const sorted = days.slice(0, -14).map((x) => x.n).sort((a, b) => a - b), typical = sorted[Math.floor(sorted.length / 2)] || 0;
    let through = null;
    for (const x of days) { x.complete = x.n >= 0.7 * typical; if (x.complete) through = x.d; else break; }
    if (through) for (const x of days) if (x.d > through) x.complete = false;
    const weekStart = through ? day(new Date(Date.parse(through + 'T00:00:00Z') - 6 * 864e5).toISOString()) : day(start.toISOString());
    const where = `date_occ >= '${weekStart}' AND date_occ < '${day(new Date(Date.parse((through || day(end.toISOString())) + 'T00:00:00Z') + 864e5).toISOString())}'`;
    const [top, against] = await Promise.all([
      soql({ $select: 'nibr_description, count(*) as n', $where: where, $group: 'nibr_description', $order: 'n DESC', $limit: 6 }),
      soql({ $select: 'crime_against, count(*) as n', $where: where, $group: 'crime_against' }),
    ]);
    res.setHeader('Cache-Control', 'public, s-maxage=3600, stale-while-revalidate=21600');
    res.status(200).json({
      fetched_utc: new Date().toISOString(),
      newest_report: day(newest.last_rptd), complete_through: through, week_from: weekStart,
      days, top: top.map((t) => ({ name: tidy(t.nibr_description), n: +t.n })),
      against: Object.fromEntries(against.filter((a) => ['Person', 'Property', 'Society'].includes(a.crime_against)).map((a) => [a.crime_against, +a.n])),
    });
  } catch (e) {
    res.setHeader('Cache-Control', 'no-store');
    res.status(502).json({ error: 'LA open data did not answer; try again later' });
  }
};

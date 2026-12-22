// scrape_team_salaries.js
//
// What this does:
//   Collects the "Salaries" table from every NBA team's season page on Basketball-Reference
//   (30 teams x 12 seasons = 360 pages) and puts all of it into one CSV file.
//   This is web scraping: the script loads each page, finds the table in the page's HTML,
//   and copies the rows out instead of us copying them by hand.
//
//
// How to run the script:
//   1. Open any page on www.basketball-reference.com in Chrome
//   2. Open the console: View > Developer > JavaScript Console (Cmd+Option+J on a Mac)
//   3. Paste this whole file and press Enter. Chrome might ask to type "allow pasting" first
//   4. Check progress by typing salaryData.status and salaryData.done.length
//      (keep the tab open and don't go to another page while it runs)
//   5. When the status is 'finished', type copy(toCsv(salaryData.rows)), then paste into a text file
//   To test with just one page first, change the lists below to seasons = [2020] and teams = ['GSW'].
//
// Rules we followed (checked robots.txt on 11/4/2026):
//   - Team season pages (/teams/XXX/YEAR.html) are allowed
//   - The site asks for at least 3 seconds between requests, so we wait 4 seconds
//   - If the site says "slow down" (error 429), the script stops right away

// ---- Setup: which pages to load ----
// These are the team codes Basketball-Reference uses (BRK = Brooklyn, CHO = Charlotte, PHO = Phoenix)
const teams = ['ATL','BOS','BRK','CHO','CHI','CLE','DAL','DEN','DET','GSW','HOU','IND','LAC','LAL',
               'MEM','MIA','MIL','MIN','NOP','NYK','OKC','ORL','PHI','PHO','POR','SAC','SAS','TOR',
               'UTA','WAS'];

// The season is the year it ENDS, so 2015 means the 2014-15 season and 2026 means 2025-26
const seasons = [];
for (let y = 2015; y <= 2026; y++) seasons.push(y);

const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));


// ---- Step 1: find the salaries table inside a page ----
// The table has the id "salaries2". On some pages the site hides it inside an HTML comment,
// so if we can't find it normally, we look inside the comments too.
function findSalariesTable(html) {
  let table = new DOMParser().parseFromString(html, 'text/html').querySelector('#salaries2');
  if (!table) {
    for (const match of html.matchAll(/<!--([\s\S]*?)-->/g)) {
      if (match[1].includes('id="salaries2"')) {
        table = new DOMParser().parseFromString(match[1], 'text/html').querySelector('#salaries2');
        break;
      }
    }
  }
  return table;
}


// ---- Step 2: go through all 360 pages, one at a time ----
// Results are stored in window.salaryData so we can check on progress while it runs.
window.salaryData = { rows: [], done: [], errors: [], status: 'running', stop: false };

(async () => {
  for (const season of seasons) {
    for (const team of teams) {
      if (window.salaryData.stop) { window.salaryData.status = 'stopped'; return; }

      const path = `/teams/${team}/${season}.html`;
      try {
        const response = await fetch(path, { credentials: 'omit' });

        if (response.status === 429) {            // the site told us to slow down, so we stop
          window.salaryData.status = 'stopped-429';
          return;
        }
        if (!response.ok) {
          window.salaryData.errors.push([path, response.status]);
        } else {
          const table = findSalariesTable(await response.text());
          if (!table) {
            window.salaryData.errors.push([path, 'no salaries table']);
          } else {
            // Each table row is one player. The player's ID is hidden in the name cell
            // (data-append-csv) and the exact salary is in the salary cell (csk).
            for (const tr of table.querySelectorAll('tbody tr')) {
              if (tr.classList.contains('thead')) continue;     // skip repeated header rows
              const nameCell = tr.querySelector('[data-stat="player"]');
              const salaryCell = tr.querySelector('[data-stat="salary"]');
              if (!nameCell || !salaryCell) continue;
              window.salaryData.rows.push([
                season,
                team,
                nameCell.getAttribute('data-append-csv'),       // player_id
                nameCell.textContent.trim(),                    // player
                salaryCell.getAttribute('csk') || ''            // salary in dollars (blank if none)
              ]);
            }
            window.salaryData.done.push(path);
          }
        }
      } catch (error) {
        window.salaryData.errors.push([path, String(error)]);
      }

      await sleep(4000);        // wait 4 seconds before the next page
    }
  }
  window.salaryData.status = 'finished';
})();


// ---- Step 3: once status is 'finished', turn the rows into CSV text ----
function toCsv(rows) {
  // put quotes around any value that has a comma or a quote in it
  const quote = s => /[",\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
  const lines = ['season,team,player_id,player,salary'];
  for (const [season, team, playerId, player, salary] of rows) {
    lines.push([season, team, playerId ?? '', quote(player), salary].join(','));
  }
  return lines.join('\n') + '\n';
}

// After it finishes, run: toCsv(window.salaryData.rows)

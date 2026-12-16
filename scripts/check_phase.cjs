// Exercise the functions actually shipped in the standalone page.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const html = fs.readFileSync(require.resolve('../docs/index.html'), 'utf8');
const script = html.split('<script>')[1].split('</script>')[0];
new Function(script); // syntax check, without running the animation
const math = script.slice(script.indexOf('function rhoStar'), script.indexOf('const R_TRI'));
const region = script.slice(script.indexOf('const blindAnchors'), script.indexOf('const phaseText'));
const { phaseAt, cMax4 } = new Function(math + script.match(/const R_TRI = [^;]+;/)[0]
  + region + '\nreturn {phaseAt, cMax4}')();
assert.ok(Math.abs(cMax4(.90) - 10773/2486000) < 1e-14);
for (const [r, s, result] of [
  [.90,.654566,'gain'], [.90,.654567,'open'], [.90,.660,'open'],
  [.90,.667,'linear'], [.90,.680,'linear'], [.901,.680,'open'],
  [.90,.810,'linear'], [.90,.82,'both'], [.90,.91,'outside'],
  [.97,.40,'blind'], [.99,.50,'blind'], [.98,.50,'unstable'],
  [.99,.72,'unstable'], [.995,.80,'unstable']
]) assert.equal(phaseAt(r,s), result, 'r=' + r + ' s=' + s);
console.log('Phase boundaries and quartic coefficient passed.');

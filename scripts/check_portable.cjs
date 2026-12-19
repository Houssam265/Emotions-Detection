/* Contrôle facultatif avec Node.js sur la démo générée localement. */
const fs = require("node:fs");
const vm = require("node:vm");
const page = fs.readFileSync("Demo_hors_ligne.html","utf8");
const source = page.split("<script>")[1].split("const el=")[0];
const predict = vm.runInNewContext(source + "\npredict", { atob });
const test = JSON.parse(fs.readFileSync("data/test.json","utf8"));
const rows = fs.readFileSync("results/baseline_predictions.csv","utf8").trim().split(/\r?\n/).slice(1);
let compared=0, matches=0, maxError=0;
for (const [i, [text, y, id]] of test.entries()){
    const [uid, label, predicted, ...scores]=rows[i].split(",");
    if(id!==uid)throw Error("Identifiant différent");
    const values=predict(text);
    if(!values)continue;
    ++compared;
    const target=scores.map(Number);
    if(values.indexOf(Math.max(...values))===target.indexOf(Math.max(...target)))++matches;
    maxError=Math.max(maxError,...values.map((x,j)=>Math.abs(x-target[j])));
}
console.log({total:test.length,compared,matches,maxError});
if(matches!==compared || maxError>1e-5)throw Error("Prédictions incohérentes");

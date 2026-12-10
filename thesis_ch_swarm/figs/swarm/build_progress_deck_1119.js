const pptxgen = require("pptxgenjs");
const { applyTheme } = require("/root/.claude/skills/synced/da1da4fd-c735-4159-ad75-c676b431e576_b7570e54-f1be-4cc7-8499-9ef9476b54ed/pptx/scripts/apply_theme.js");
const IMG = "/home/claude/deck/img/";
const THEME = { name: "Opportunistic Swarm", headFontFace: "Arial", bodyFontFace: "Arial",
  colors: { dk1: "14213D", lt1: "FCFCFB", dk2: "3B4558", lt2: "EEF1F6", accent1: "2A78D6", accent2: "EB6834", accent3: "1F5FB0", accent4: "C2410C", accent5: "5A6475", accent6: "8FBAF0", hlink: "1F5FB0", folHlink: "5A6475" } };
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; pres.title = "Opportunistic Swarm: Progress Nov 19"; pres.author = "Nitesh Kumar";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;
pres.defineSlideMaster({ title: "COVER", background: { color: C.text1 },
  objects: [{ placeholder: { options: { name: "title", type: "title", x: 0.9, y: 2.35, w: 11.5, h: 1.5, fontSize: 60, bold: true, color: C.background1, align: "left", valign: "top", margin: 0 }, text: "" } }] });
pres.defineSlideMaster({ title: "CONTENT", background: { color: C.background1 },
  objects: [{ placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.72, w: 12.1, h: 0.75, fontSize: 32, bold: true, color: C.text1, align: "left", valign: "top", margin: 0 }, text: "" } }],
  slideNumber: { x: 12.2, y: 7.0, w: 0.6, h: 0.3, fontSize: 10, color: C.accent5, align: "right" } });
const S1 = "Plan and training", S2 = "Inputs", S3 = "Fork and five choices";
function head(sec, eyebrow, title) {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: sec });
  s.addText(eyebrow, { x: 0.6, y: 0.4, w: 12.1, h: 0.3, fontSize: 12, bold: true, color: C.accent3, charSpacing: 1.5, isTextBox: true, margin: 0 });
  s.addText(title, { placeholder: "title" });
  return s;
}
function pic(sec, eyebrow, title, img, pw, ph, alt, big, bad, lab, pts) {
  const s = head(sec, eyebrow, title);
  const bx = 0.6, by = 1.7, bw = 8.8, bh = 5.2;
  let w = bw, h = bw * ph / pw; if (h > bh) { h = bh; w = bh * pw / ph; }
  s.addImage({ path: IMG + img, x: bx + (bw - w) / 2, y: by + (bh - h) / 2, w, h, altText: alt });
  const sx = 9.7, sw = 3.05;
  s.addText(big, { x: sx, y: 1.95, w: sw, h: 0.85, fontSize: 46, bold: true, color: bad ? C.accent4 : C.accent1, isTextBox: true, margin: 0, valign: "top" });
  s.addText(lab, { x: sx, y: 2.9, w: sw, h: 1.0, fontSize: 12, color: C.accent5, isTextBox: true, margin: 0, valign: "top" });
  s.addText(pts.map((t, i) => ({ text: t, options: { breakLine: i < pts.length - 1, paraSpaceAfter: 12 } })), { x: sx, y: 4.0, w: sw, h: 2.9, fontSize: 15, color: C.text2, isTextBox: true, margin: 0, valign: "top" });
}
function wide(sec, eyebrow, title, img, pw, ph, alt, caption) {
  const s = head(sec, eyebrow, title);
  const bx = 0.6, by = 1.65, bw = 12.13, bh = 4.95;
  let w = bw, h = bw * ph / pw; if (h > bh) { h = bh; w = bh * pw / ph; }
  s.addImage({ path: IMG + img, x: bx + (bw - w) / 2, y: by + (bh - h) / 2, w, h, altText: alt });
  s.addText(caption, { x: 0.6, y: 6.72, w: 11.4, h: 0.35, fontSize: 14, color: C.text2, isTextBox: true, margin: 0, valign: "top" });
}
function full(sec, eyebrow, title, img, pw, ph, alt) {
  const s = head(sec, eyebrow, title);
  const bx = 0.6, by = 1.62, bw = 12.13, bh = 5.33;
  let w = bw, h = bw * ph / pw; if (h > bh) { h = bh; w = bh * pw / ph; }
  s.addImage({ path: IMG + img, x: bx + (bw - w) / 2, y: by + (bh - h) / 2, w, h, altText: alt });
}
function cards(sec, eyebrow, title, items) {
  const s = head(sec, eyebrow, title);
  const n = items.length, gap = 0.3, x0 = 0.6, W = 12.13, w = (W - gap * (n - 1)) / n, y = 1.85, h = 4.6;
  items.forEach((it, k) => {
    const x = x0 + k * (w + gap);
    s.addShape(pres.ShapeType.roundRect, { x, y, w, h, rectRadius: 0.12, fill: { color: C.background2 }, line: { type: "none" } });
    s.addText(it.step, { x: x + 0.3, y: y + 0.3, w: w - 0.6, h: 0.3, fontSize: 11, bold: true, color: C.accent3, charSpacing: 1.5, isTextBox: true, margin: 0 });
    s.addText(it.h, { x: x + 0.3, y: y + 0.65, w: w - 0.6, h: 0.75, fontSize: 20, bold: true, color: C.text1, isTextBox: true, margin: 0, valign: "top" });
    const paras = it.txt.map((t, i) => ({ text: t, options: { breakLine: true, paraSpaceAfter: 9, color: C.text2 } }));
    if (it.res) paras.push({ text: it.res, options: { bold: true, color: C.text1 } }); else paras[paras.length - 1].options.breakLine = false;
    s.addText(paras, { x: x + 0.3, y: y + 1.45, w: w - 0.6, h: h - 1.7, fontSize: 14, isTextBox: true, margin: 0, valign: "top" });
  });
}
function table(sec, eyebrow, title, rows, colW, aligns, pts) {
  const s = head(sec, eyebrow, title);
  const tw = colW.reduce((a, b) => a + b, 0);
  const data = rows.map((r, i) => r.map((t, j) => ({ text: t, options: { bold: i === 0 || (i === rows.length - 1 && aligns.length > 2), align: aligns[j], color: C.text1, fill: { color: i === 0 ? C.background2 : C.background1 } } })));
  s.addTable(data, { x: 0.6, y: 1.9, w: tw, colW, fontSize: 16, rowH: 0.55, valign: "middle", border: { type: "solid", pt: 0.75, color: "D5DAE3" }, margin: [0.05, 0.12, 0.05, 0.12] });
  const sx = 0.6 + tw + 0.5;
  s.addText(pts.map((t, i) => ({ text: t, options: { breakLine: i < pts.length - 1, paraSpaceAfter: 14 } })), { x: sx, y: 1.9, w: 12.73 - sx, h: 4.4, fontSize: 16, color: C.text2, isTextBox: true, margin: 0, valign: "top" });
}
// 1 cover
pres.addSection({ title: S1 });
{ const s = pres.addSlide({ masterName: "COVER", sectionTitle: S1 });
  s.addText("PROGRESS UPDATE", { x: 0.9, y: 1.85, w: 8, h: 0.3, fontSize: 13, bold: true, color: C.accent6, charSpacing: 2, isTextBox: true, margin: 0 });
  s.addText("Opportunistic swarm", { placeholder: "title" });
  s.addText("Training maps, training, the input study, and a richer action that lets robots choose their swarm partners", { x: 0.9, y: 3.75, w: 9.6, h: 1.1, fontSize: 22, color: C.background2, isTextBox: true, margin: 0, valign: "top" });
  s.addText("Nitesh Kumar  ·  19 November 2026", { x: 0.9, y: 5.35, w: 8, h: 0.4, fontSize: 16, color: C.accent6, isTextBox: true, margin: 0 }); }
// 2 plan
cards(S1, "THE PLAN", "Four steps since the last update", [
  { step: "STEP 1", h: "Design the maps", txt: ["Hub, any-direction, lane and depot maps, so one policy meets robots flying alone and robots flying in convoys."], res: "9 map types in one mix, 98 new maps kept for testing" },
  { step: "STEP 2", h: "Train and test", txt: ["Train from scratch on the mix, then compare with the heuristic on maps never seen in training."], res: "14.2% lower cost than the heuristic" },
  { step: "STEP 3", h: "Study the inputs", txt: ["Hide groups of inputs from the trained policy, then retrain without the ones that cost nothing to hide."], res: "7 of 16 inputs removed, 9 remain" },
  { step: "STEP 4", h: "Fix the fork", txt: ["Explain the one clear loss, then give each robot a choice of swarm partners."], res: "Fork loss from +11.5% to +0.5% in a first check" }]);
// 3-5
full(S1, "TRAINING MAPS", "Nine map types, from lone robots to convoys", "training_map_types.png", 2400, 1050,
  "One example map of each of the nine map types used for training, and the share of each type in the training mix");
pic(S1, "TRAINING", "Four runs from scratch, 5M steps each", "training_curves.png", 1680, 810, "Evaluation cost during training for the four runs, with the heuristic as a dashed line", "≈ 200", false, "cost at the end; the heuristic is 217.5 and solo flight 341",
  ["Best checkpoints: 194 and 203 with 16 inputs, 199 and 199 with 9 inputs.", "About 11.5 hours for two runs side by side on one PC."]);
pic(S1, "RESULT ON NEW MAPS", "Tested on 98 maps never seen in training", "mix_v3_heldout_slide.png", 1904, 1060, "Cost of the learned policy against the heuristic for each map type on 98 new maps", "−14.2%", false, "cost against the heuristic over the whole mix (seeds −14.0% and −14.4%). Cost = 0.4 × arrival time + position uncertainty",
  ["Better on 69 of 98 maps. Largest gains where robots fly alone: −22% and −25%.", "One clear loss: fork maps, +13.3%."]);
// 6-7
pres.addSection({ title: S2 });
pic(S2, "INPUT STUDY", "Hiding inputs shows which ones the policy needs", "inputs_hide_test.png", 1860, 1035, "Change in cost when each group of inputs is hidden from the trained policy, and when the seven removed inputs are hidden together", "7 of 16", false, [{ text: "inputs can be hidden at no cost.", options: { breakLine: true } }, { text: "All seven hidden at once: \u22120.6%\u00A0\u00B1\u00A00.7" }],
  ["Hiding the swarm\u2019s goal agreement breaks the policy: only 20% of the robots arrive.", "The in-a-swarm flag (+6.1%) and the landmarks on the route (+3.1%) also matter.", "The neighbour inputs are kept to be safe: scrambling one changes 7 to 20% of join decisions."]);
pic(S2, "RETRAINING WITH 9 INPUTS", "Retrained from scratch with the nine that remain", "inputs_9_vs_16.png", 1680, 840, "Cost against the heuristic per map type with 16 inputs and with 9 inputs", "−13.7%", false, "with 9 inputs, against −14.2% with 16 inputs",
  ["The same where robots fly alone. One depot +3.4% and merge +5.0% worse.", "Removing the seven costs a little in convoys. Two seeds per input set."]);
// 8-12
pres.addSection({ title: S3 });
pic(S3, "THE FORK LOSS", "Why fork maps are the one clear loss", "fork_loss_paths.png", 1764, 1386, "True paths on one fork map for the heuristic and the learned policy", "+51 s", true, "later arrival than the heuristic on fork maps, with no lower position uncertainty",
  ["The two-action policy joins all 20 robots at the depot, and a swarm flies one route.", "A robot cannot choose its partners, and leaving alone costs 552 against 236 for staying."]);
table(S3, "A RICHER ACTION", "Five choices instead of two",
  [["Choice", "What the robot accepts"], ["Solo", "No swarm at all"], ["Limit 18°", "A swarm that turns its course by at most 18°"], ["Limit 30°", "A swarm that turns its course by at most 30°"], ["Limit 46°", "A swarm that turns its course by at most 46°"], ["Any", "Every swarm in range, the old “cooperate”"]],
  [1.9, 5.6], ["left", "left"],
  ["A swarm holds only while every member is inside its own limit.", "A robot whose limit is exceeded leaves and regroups with robots heading its way.", "With only “solo” and “any” in use, this is exactly the two-action policy."]);
pic(S3, "FIVE CHOICES: FIRST CHECK", "A short training run with the new action", "five_choices_check.png", 1860, 840, "Cost against the heuristic per map type for two actions and five choices, and which choice is taken", "+0.5%", false, "on fork maps against the heuristic; it was +11.5% with two actions",
  ["It learned the 30° limit by itself and uses it on the depot maps.", "Any-direction and shared-route hub maps are about 4% worse; whole mix −13.3% against −14.0%."]);
wide(S3, "FIVE CHOICES: PATHS ON A FORK MAP", "The same fork map with five choices", "fork_paths_three.png", 2262, 1131,
  "True paths on one fork map for the heuristic, the two-action policy and the five-choice policy",
  "Cost on this map: heuristic 157, two actions 200, five choices 171.");
table(S3, "FIVE CHOICES: MORE TRAINING", "Trained further on the normal map mix",
  [["Cost against the heuristic", "Two actions", "First check", "More training"], ["Fork", "+11.5%", "+0.5%", "+7.4%"], ["Any direction", "−25.6%", "−22.6%", "−23.9%"], ["Hub maps, shared routes", "−7.8%", "−4.4%", "−7.0%"], ["One depot", "−2.6%", "−0.5%", "−3.1%"], ["Shallow crossing", "+0.5%", "−3.3%", "−4.5%"], ["Whole mix, 98 maps", "−14.0%", "−13.3%", "−14.1%"]],
  [3.5, 1.45, 1.45, 1.6], ["left", "right", "right", "right"],
  ["Crossing-traffic maps are back at the level of the two-action policy.", "The fork gain faded: forks are 4.5% of the normal mix, and the policy moved from the 30° limit to 46° and “any”.", "Overall equal to the two-action policy. The two runs gave −13.0% and −15.2%."]);
cards(S3, "STATUS", "Where this stands", [
  { step: "DONE", h: "Maps, training, inputs", txt: ["One policy for the whole mix: 14.2% below the heuristic on 98 new maps.", "Input study and retraining: 9 inputs give −13.7%, a little worse in convoys.", "Fork loss explained; five choices remove it when forks are common in training."] },
  { step: "LATEST RESULT", h: "Five choices on the normal mix", txt: ["Two more runs, 1M steps each: crossing-traffic maps recovered, the fork gain mostly faded (+7.4%)."], res: "Overall −14.1%, equal to the two-action policy at −14.0%." },
  { step: "TO DECIDE", h: "Next runs", txt: ["A full five-choice run from scratch with two seeds, or a larger share of fork maps in training.", "Keep 16 inputs, or accept 3 to 5% on convoy maps for 9."] }]);
const OUT = "Opportunistic_Swarm_Progress_2026-11-19_v4.pptx";
pres.writeFile({ fileName: OUT }).then(() => applyTheme(OUT, THEME)).then(() => console.log("written", OUT)).catch(e => { console.error(e); process.exit(1); });

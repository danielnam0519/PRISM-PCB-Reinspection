"""Summarize completed, paired PRISM A/B reviewer exports. No simulated observations."""
import csv,sys,statistics
def read(path,person):
    with open(path,encoding="utf-8-sig",newline="") as f:rows=list(csv.DictReader(f))
    assert len(rows)==40 and len({x["id"] for x in rows})==40, "40 unique judgments per participant required"
    assert all(x["participant"]==person and x["reference"] in ("normal","shifted","bridge") and x["response"] in ("normal","defect","hold") and float(x["seconds"])>=0 for x in rows)
    return rows
if __name__=="__main__":
    a=read(sys.argv[1],"A");b=read(sys.argv[2],"B")
    reverse={r["id"]:r for r in b}
    assert all(reverse[r["id"]]["overlay"]!=r["overlay"] and reverse[r["id"]]["reference"]==r["reference"] for r in a)
    w=csv.writer(sys.stdout);w.writerow(["participant","overlay","n","mean_s","median_s","missed","false_alarm","held"])
    for who,rows in [("A",a),("B",b),("pooled",a+b)]:
        for flag in ["0","1"]:
            s=[r for r in rows if r["overlay"]==flag]; t=[float(r["seconds"]) for r in s]
            w.writerow([who,flag,len(s),round(statistics.mean(t),3),round(statistics.median(t),3),sum(r["reference"]!="normal" and r["response"]=="normal" for r in s),sum(r["reference"]=="normal" and r["response"]=="defect" for r in s),sum(r["response"]=="hold" for r in s)])

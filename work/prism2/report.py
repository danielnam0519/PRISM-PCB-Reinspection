import csv,io,json,zipfile
from pathlib import Path
from PIL import Image,ImageDraw
from reportlab.lib.pagesizes import A4
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from generate import OUT,ROOT

def main():
    R=json.loads((OUT/"results.json").read_text())
    pdfmetrics.registerFont(TTFont("KR","C:/Windows/Fonts/malgun.ttf"))
    pdfmetrics.registerFont(TTFont("KB","C:/Windows/Fonts/malgunbd.ttf"))
    c=Canvas(str(ROOT/"outputs/PRISM_SMT_research.pdf"),pagesize=A4);width,height=A4
    c.setTitle("PRISM 합성 SMT 검사 데이터 실험 결과")
    def text(x,y,s,size=10,bold=False,color="#20352e"):
        c.setFillColor(HexColor(color));c.setFont("KB" if bold else "KR",size);c.drawString(x,height-y,s)
    def header(num,title):
        text(42,48,"PRISM  /  PCB 재검사 보조 연구",10,True,"#277157")
        text(42,92,title,23,True)
        c.setStrokeColor(HexColor("#b6cfc2"));c.line(42,height-112,width-42,height-112)
        text(42,808,"한국외국어대학교 전자공학과  ·  합성 데이터 예비 실험",9)
        text(520,808,f"{num} / 3",9)
    def body(y,*lines):
        for line in lines:text(42,y,line,10.5);y+=19
    def table(y,cols,rows):
        for i,row in enumerate(rows):
            c.setFillColor(HexColor("#e1efe8" if i==0 else ("#f4f7f5" if i%2 else "#ffffff")))
            c.rect(42,height-y-6,511,25,fill=1,stroke=0)
            for x,v in zip(cols,row):text(x,y,str(v),10.2,i==0)
            y+=25
    header(1,"학습 데이터와 검증 방법")
    body(142,"부품 한 개를 중심으로 자른 96 × 96 흑백 검사 영상에서 밀림과 쇼트를 찾고,",
         "불량 가능성이 높은 영상을 우선 검토하도록 정렬하는 PC용 시제품을 제작했다.")
    text(42,215,"데이터 구성",15,True)
    table(252,[50,165,266,374,470],[["분할","정상","밀림","쇼트","합계"],["학습","56,296","25,902","17,802","100,000"],["검증","2,778","1,332","890","5,000"],["시험","2,808","1,273","919","5,000"]])
    body(379,"난수 시드 122026으로 클래스 확률을 한 번 뽑고 매 이미지의 상태를 독립 추첨했다.",
         "정상이 더 자주 나오도록 가중한 추첨이며 세 상태의 실제 장수는 미리 고정하지 않았다.",
         "기판 도안 4,400개를 분할별로 나누고 도안마다 25장을 생성했다. 전체 11만 장을",
         "다시 읽어 JPEG 중복과 분할 간 도안 중복을 확인하고, 결함 상자의 좌표를 검증했다.")
    text(42,494,"검출기와 모델 선택",15,True)
    body(528,"밝은 금속 단자의 분포에서 부품 방향과 위치를 추정한다. 부품 전체 영역을 보는",
         "작은 신경망이 밀림을 판정하고, 양쪽 핀 사이 열 곳에 같은 신경망을 적용해 쇼트를",
         "찾는다. 각 신경망은 불량 점수와 상자 좌표 보정값을 출력한다. 입력은 이미지 픽셀이다.",
         "학습 이미지 전체를 10회 사용했다. 검증 세트의 Macro-F1과 위치 재현율로 8번째",
         "모델을 선택했다. 시험 세트에는 선택한 모델과 임곗값을 고정해 적용했다.")
    text(42,678,"실험 범위",15,True)
    body(711,"형상이 정해진 단일 부품의 합성 이미지로 수행했다. 실제 AOI 이미지, 미삽 사례,",
         "다중 부품 영상에 대한 검출 성능과 작업자의 판정시간은 후속 검증 항목이다.")
    c.showPage();header(2,"독립 시험 세트의 성능과 오류")
    body(145,"5,000장 중 4,928장을 올바르게 판정했다. 정확도는 98.56%, Macro-F1은 0.9825였다.",
         "오류 72건 중 51건은 쇼트를 정상으로, 21건은 정상을 쇼트로 판정한 경우였다.")
    text(42,215,"실제 유형별 판정 결과",15,True)
    table(248,[50,185,298,411],[["실제 유형","정상으로 판정","밀림으로 판정","쇼트로 판정"],["정상","2,787","0","21"],["밀림","0","1,273","0"],["쇼트","51","0","868"]])
    body(377,"예측 유형이 맞고 정답과 예측 상자의 IoU가 0.5 이상인 경우를 위치 검출 성공으로",
         "계산했다. 밀림 재현율은 100.00%, 쇼트 재현율은 93.91%였다.")
    text(42,449,"시험 이미지 사례",15,True)
    records=list(csv.DictReader((OUT/"test_predictions.csv").open()))
    pairs=[("shifted","shifted","밀림 검출"),("bridge","bridge","쇼트 검출"),("bridge","normal","쇼트 미탐"),("normal","bridge","정상 오탐")]
    with zipfile.ZipFile(OUT/"PRISM_test_01.zip") as z:
        doc=json.loads(z.read("annotations.json"));images={i["id"]:i for i in doc["images"]};anno={a["image_id"]:a for a in doc["annotations"]}
        for i,(gt,pred,label) in enumerate(pairs):
            row=next(r for r in records if r["true_class"]==gt and r["pred_class"]==pred);uid=int(row["image_id"])
            im=Image.open(io.BytesIO(z.read(images[uid]["file_name"]))).convert("RGB").resize((288,288),Image.Resampling.NEAREST);dd=ImageDraw.Draw(im)
            if uid in anno:
                x,y,w,h=anno[uid]["bbox"];dd.rectangle((x*3,y*3,(x+w)*3-1,(y+h)*3-1),outline="#3cff96",width=4)
            if pred!="normal":
                box=[float(row[k])*3 for k in ("x1","y1","x2","y2")];dd.rectangle(box,outline="#ffae33",width=2)
            x=42+i*131;c.drawImage(ImageReader(im),x,height-598,width=119,height=119);text(x,619,label,10.5,True)
    body(659,"초록 상자는 합성 정답, 주황 상자는 모델 예측이다. 위 사례는 각각 해당 판정 조합의",
         "첫 번째 시험 사례다. 쇼트 미탐은 높은 전체 정확도만으로 보기 어려운 오류다.",
         "단일 PC에서 30장 예열 후 500장의 JPEG 디코딩·전처리·모델 판정을 측정했다.",
         "중앙값 3.00 ms, 95백분위 4.10 ms였다. 화면 표시와 작업자 응답시간은 제외했다.")
    c.showPage();header(3,"재검사 순위와 작업자 평가")
    body(145,"시험 세트에서 정상·불량 비율을 정해 100장 검사 목록을 만들었다. 같은 목록을",
         "무작위 순서와 모델 추천 순서로 각각 검토할 때 첫 20장에 든 실제 불량을 셌다.",
         "각 조건은 200회 반복했다. 목록 하나 안에서는 중복이 없으며, 반복 간 재사용은 허용했다.")
    text(42,237,"첫 20장에 포함된 불량 수",15,True)
    table(270,[50,217,376],[["100장 중 불량 수","무작위 순서 평균","PRISM 순서 평균"],*[[v["defects"],f'{v["random_top20"]:.3f}',f'{v["prism_top20"]:.3f}'] for v in R["queue"]]])
    body(398,"불량 10장 조건에서는 불량의 절반을 보기까지 무작위 순서로 평균 43.49장을",
         "확인해야 했고, PRISM 순서에서는 5.00장이었다. 이는 확인 순서의 효과다.",
         "전체 판정시간이나 인건비 절감은 사람의 판정 측정 후에 계산할 수 있다.")
    text(42,501,"두 사람의 위치 표시 비교실험",15,True)
    body(538,"PC용 HTML에서 평가자 A 또는 B를 선택한다. 두 사람은 겹치지 않는 두 묶음의 사진",
         "40장을 각각 한 번씩 본다. 각 묶음은 정상 10장, 밀림 5장, 쇼트 5장으로 구성했다.",
         "A는 첫 묶음을 원본으로, 두 번째를 위치 표시 상태로 본다. B는 조건을 교차한다.",
         "정상·불량·보류를 누르면 표시 조건과 판정시간이 기록된다. 각자 CSV를 저장한다.",
         "결과 분석 스크립트는 조건별 평균·중앙 판정시간, 미탐·오탐·보류 건수를 계산한다.")
    text(42,674,"해석과 후속 검증",15,True)
    body(710,"본 결과는 동일한 합성 생성 규칙 안에서 새 도안에 대한 성능을 평가한 것이다.",
         "AI-Hub 납땜 이미지에서 성능을 다시 측정하고 사람의 판정 기록을 확보해야",
         "실제 재검사 업무에서의 효과와 적용 조건을 판단할 수 있다.")
    c.showPage();c.save()
if __name__=="__main__":main()

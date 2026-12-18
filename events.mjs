// Keys are the simulator's event ID and dialog label (p0), independent of
// floor, seed, and the number of enabled buttons in the current dialog.
const leave="立ち去る",remove="カードを削除",upgrade="カードを強化",transform="カードを変化";
const events={
  "Accursed Blacksmith":["呪われた鍛冶場",{0:upgrade,1:"道具を探す（呪い）",2:leave}],
  Addict:["中毒者",{0:"{0} Gでレリックを買う",4:"レリックを盗む（呪い）",5:leave}],
  "Back to Basics":["基本に返れ",{0:remove,1:"ストライクと防御を強化"}],
  Beggar:["物乞い",{0:"{0} Gを寄付",4:remove,5:leave}],
  "Big Fish":["大きな魚",{0:"バナナで回復",2:"ドーナツで最大HPを増やす",4:"箱を開ける（呪い）"}],
  "Bonfire Elementals":["焚き火の精霊",{2:"カードを捧げる"}],
  Colosseum:["コロシアム",{0:"中に入る",1:"戦う",2:"逃げる",3:"もう一度戦う"}],
  "Cursed Tome":["呪われた本",{0:"読む",1:"読み進める",2:"読み進める",3:"読み進める",4:"読むのをやめる",5:"本を取る",7:leave}],
  "Dead Adventurer":["冒険者の亡骸",{0:"遺品を探す",1:leave,2:"戦う",3:"さらに探す"}],
  Designer:["デザイナー",{1:"調整（{0} G）",2:"整理（{0} G）",3:"フルサービス（{0} G）",4:"殴る"}],
  "Drug Dealer":["ドラッグディーラー",{0:"J.A.X.を得る",1:"2枚を変化",2:"変異性筋肥大を得る"}],
  Duplicator:["複製の祠",{0:"カードを複製",1:leave}],
  FaceTrader:["顔商人",{0:"顔に触らせる",2:"顔を交換",3:leave}],
  Falling:["落下",{1:"スキルを失う",3:"パワーを失う",5:"アタックを失う",8:"無事に着地"}],
  "Forgotten Altar":["忘れられた祭壇",{0:"黄金の偶像を捧げる",2:"血を捧げる",6:"祭壇を壊す"}],
  "Fountain of Cleansing":["浄化の泉",{0:"呪いを取り除く",1:leave}],
  Ghosts:["亡霊の議会",{0:"亡霊になる",3:"亡霊になる",2:"断る"}],
  "Golden Idol":["黄金の偶像",{0:"偶像を取る",1:leave,2:"走って逃げる（負傷）",3:"岩を受け止める",5:"身を隠す（最大HP減少）"}],
  "Golden Shrine":["黄金の祠",{0:"祈る",2:"冒涜する（呪い）",3:leave}],
  "Golden Wing":["輝く翼",{0:"祈ってカードを削除",2:"像を壊す",7:leave}],
  "Knowing Skull":["物知りの髑髏",{0:"髑髏に近づく",4:"ポーションを求める",5:"ゴールドを求める",3:"カードを求める",7:leave}],
  Lab:["研究所",{0:"ポーションを調べる"}],
  "Liars Game":["蛇の誘い",{0:"ゴールドと呪いを受け取る",2:"断る"}],
  "Living Wall":["生きた壁",{0:remove,1:transform,2:upgrade}],
  "Masked Bandits":["仮面の盗賊",{0:"全財産を渡す",1:"戦う"}],
  "Match and Keep!":["神経衰弱",{0:"カードをめくる"}],
  MindBloom:["マインドブルーム",{0:"戦争（Act 1のボスと戦う）",1:"富（ゴールドと呪い）",2:"健康（全回復と呪い）",3:"覚醒（全カード強化・回復不可）"}],
  Mushrooms:["キノコ",{0:"戦う",1:"キノコを食べる"}],
  "Mysterious Sphere":["謎の球体",{0:"開けて戦う",1:leave}],
  "N'loth":["エヌロス",{0:"レリックを交換",2:leave}],
  Neow:["ネオー",{}],
  Nest:["巣",{0:"儀式に参加",2:"ゴールドを盗む"}],
  NoteForYourself:["自分へのメモ",{1:"カードを交換",3:leave}],
  Purifier:["浄化の祠",{0:remove,1:leave}],
  "Scrap Ooze":["スクラップウーズ",{0:"手を伸ばす",4:"さらに奥を探る",3:leave}],
  SecretPortal:["秘密のポータル",{0:"ボスへ直行",1:leave}],
  SensoryStone:["感覚石",{0:"記憶を1つ辿る",1:"記憶を2つ辿る",2:"記憶を3つ辿る"}],
  "Shining Light":["輝く光",{0:"光に入る（2枚強化）",2:leave}],
  "Spire Heart":["塔の心臓",{1:"心臓を攻撃",2:"ランを終える",3:"鍵を使って最終幕へ"}],
  "The Cleric":["聖職者",{0:"治療を受ける",3:"浄化する（{0} G）",6:leave}],
  "The Joust":["馬上槍試合",{1:"殺人鬼に賭ける",4:"所有者に賭ける",6:"試合を見届ける"}],
  "The Library":["図書館",{0:"本を読む",1:"眠る"}],
  "The Mausoleum":["霊廟",{0:"棺を開ける",2:leave}],
  "The Moai Head":["モアイ像",{0:"最大HPを捧げて全回復",2:"黄金の偶像を渡す",4:leave}],
  "The Woman in Blue":["青い服の女性",{0:"ポーションを1個買う",1:"ポーションを2個買う",2:"ポーションを3個買う",4:leave,5:leave}],
  "Tomb of Lord Red Mask":["赤い仮面の王の墓",{0:"赤い仮面をかぶる",2:"全財産で仮面を買う",4:leave}],
  Transmorgrifier:["変化の祠",{0:transform,1:leave}],
  "Upgrade Shrine":["強化の祠",{0:upgrade,1:leave}],
  Vampires:["吸血鬼",{0:"最大HPを渡す",3:"血の小瓶を渡す",2:"断る"}],
  WeMeetAgain:["また会ったね",{0:"ポーションを渡す",2:"{0} Gを渡す",4:"カードを渡す",7:leave}],
  "Wheel of Change":["運命の輪",{0:"ルーレットを回す",1:"ゴールド",2:"レリック",3:"回復",4:"呪い",5:remove,6:"ダメージ"}],
  "Winding Halls":["曲がりくねった廊下",{1:"狂気を2枚得る",3:"回復と呪いを受け入れる",6:"引き返す（最大HP減少）"}],
  "World of Goop":["スライムだらけの世界",{0:"ゴールドを集める",3:"ゴールドを置いて逃げる"}]
};
export const eventName=id=>events[id]?.[0]||id||"イベント";
export function eventChoice(m,f,jp,potions){
  const text=events[m.name]?.[1][m.arg];
  const item=m.item?"（"+(potions[m.item]??jp(m.item))+"）":"";
  if(text)return text.replace("{0}",m.params?.[0]??"?")+item;
  return f.moves.filter(x=>x.kind==="EVENT").length===1?"先へ進む":"選択肢 "+(m.source+1)+item;
}

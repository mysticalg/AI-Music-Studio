// Phase Lines rendered in Mutagen 0.4.4. Each waveform has 1440 8-bit amplitudes, encoded as Base64.
const instruments = {
  "AI 808 Machine": {
    "slug": "808-machine",
    "first": 0,
    "presets": [
      "Classic 808",
      "Deep 808",
      "Sharp Electro"
    ]
  },
  "AI Bass Guitar": {
    "slug": "bass-guitar",
    "first": 3,
    "presets": [
      "Finger Bass",
      "Pick Bass",
      "Muted Bass",
      "Round Bass"
    ]
  },
  "AI Bass Synth": {
    "slug": "bass-synth",
    "first": 7,
    "presets": [
      "Sub Bass",
      "Saw Bass",
      "Square Bass",
      "Picked Bass"
    ]
  },
  "AI Clean Guitar": {
    "slug": "clean-guitar",
    "first": 111,
    "presets": [
      "Midnight sixteenths",
      "Upstroke",
      "Velvet neck",
      "Ghost stroke",
      "Glass harmonics",
      "Pocket octave",
      "Bridge lead",
      "Damped chords",
      "Filter answers",
      "Single coil funk"
    ]
  },
  "AI Drum Machine": {
    "slug": "drum-machine",
    "first": 11,
    "presets": [
      "Classic 909",
      "Tight Club",
      "Dusty Machine"
    ]
  },
  "AI Flute": {
    "slug": "flute",
    "first": 14,
    "presets": [
      "Concert Flute",
      "Breathy Alto",
      "Whistle Air",
      "Warm Low Flute"
    ]
  },
  "AI Lead Synth": {
    "slug": "lead-synth",
    "first": 18,
    "presets": [
      "Saw Lead",
      "Square Solo",
      "Soft Lead",
      "Brass Lead"
    ]
  },
  "AI Organ": {
    "slug": "organ",
    "first": 22,
    "presets": [
      "Cathedral Principal",
      "Soft Stops",
      "Bright Mixture",
      "Warm Diapason"
    ]
  },
  "AI Pad Synth": {
    "slug": "pad-synth",
    "first": 26,
    "presets": [
      "Warm Pad",
      "Analog Pad",
      "Choir Pad",
      "Slow Sweep"
    ]
  },
  "AI Piano": {
    "slug": "piano",
    "first": 30,
    "presets": [
      "Concert Grand",
      "Felt Upright",
      "Pop Piano",
      "Cinematic Hall"
    ]
  },
  "AI Pluck Synth": {
    "slug": "pluck-synth",
    "first": 34,
    "presets": [
      "Poly Pluck",
      "Bell Pluck",
      "Muted Pluck",
      "Glass Pluck"
    ]
  },
  "AI Sampler": {
    "slug": "sampler",
    "first": 38,
    "presets": [
      "Dusty Keys",
      "Tape Choir",
      "Velvet Pluck",
      "Vox Chop",
      "Sub Stab",
      "Glass Bell"
    ]
  },
  "AI Saxophone": {
    "slug": "saxophone",
    "first": 44,
    "presets": [
      "Tenor Solo",
      "Tenor Warm",
      "Tenor Air",
      "Jazz Tenor"
    ]
  },
  "AI String Synth": {
    "slug": "string-synth",
    "first": 48,
    "presets": [
      "Ensemble",
      "Soft Strings",
      "Synth Brass",
      "Warm Choir",
      "Cinema Swell",
      "Studio Section",
      "Vintage Solina",
      "Octave Ribbon",
      "Silk Pad",
      "Muted Chamber",
      "Airy Tremolo",
      "Dark Legato",
      "Glass Arcs",
      "Dream Cascade",
      "Wide Overture",
      "Rosin Lead",
      "Analog Sweep",
      "Halo Choir",
      "Frozen Bow",
      "Pulse Ensemble",
      "Detuned Wash",
      "Ribbon Machine",
      "Golden Swell",
      "Velvet Brass",
      "Aurora Choir",
      "Neon Strings",
      "Mono Cello",
      "Nordic Bloom",
      "Cathedral Pad",
      "Lush Motion"
    ]
  },
  "AI Strings": {
    "slug": "strings",
    "first": 78,
    "presets": [
      "Chamber Ensemble",
      "Lush Section",
      "Pizzicato Stage",
      "Cinematic Swell"
    ]
  },
  "AI TB303": {
    "slug": "tb303",
    "first": 82,
    "presets": [
      "Acid Saw",
      "Acid Square",
      "Rounded 303",
      "Reso Line"
    ]
  },
  "AI VEC1 Drum Pads": {
    "slug": "vec1-drum-pads",
    "first": 86,
    "presets": [
      "Studio Kit"
    ]
  },
  "AI Violin": {
    "slug": "violin",
    "first": 87,
    "presets": [
      "Solo Legato",
      "Expressive Vibrato",
      "Studio Section",
      "Rosin Accent"
    ]
  },
  "Virus Synth": {
    "slug": "virus-synth",
    "first": 91,
    "presets": [
      "Init Saw",
      "Init Square",
      "Wide Pad",
      "Mono Lead",
      "TF Rectify Cm",
      "Feedy Seq Cm",
      "Rhy Arp",
      "Solar Systems Seq Cm",
      "Zipp Cm",
      "Squib Fm",
      "Infinity Dbm",
      "Rev UFO Cm",
      "Lazer Gallop Bbm",
      "Deep Solar Bass Cm",
      "Wavepad Cm",
      "Tweeker",
      "Poly Sin Fm",
      "Omni Cm",
      "Mystery G",
      "Big Sweep Cm"
    ]
  }
};

const recordings = {
  "afterimage": {
    "seconds": 360.0,
    "wave": "pUo6NUk9PkFGY0JCOjI5Tjl7h46po3JoUmlQVk1IWEJMQUNBVUVDRkg+SUVOXkRFR36NfnyPd6KofXdaTF5iaFRkdYuQaXKmZ01QXlhhYlFzXVRlXltkWl9ze2WGY3NufmZ2XW96iY19jsmj3K+lxp3YwMO0w7ut0rvev9Ws79jIsKrWzsSjv8LTtsKV2s2X4qjEntKtx8invr/Isd+7qNi17MzKotXDv7Scw8DNp8TE06uT7qXOn9e4xKfFr8bLwNW/za7p1sDJrtfHyK7Gxsypr6nYz6rrt8yprdK+x6zNzsG/2rjB2brp09az8K6rxanrusyusbzfuK3wts2k2sbNrrPh2MjG373TtOvBz8+43sfMs9XFptW2tNfRwvfHyre4+brNv+jC17y5+szJvvbJzbf2u7rSufC8x7rIxsXUt/DOxrX7u8W3v/LC0Mb/ycjIu+nV0cftvMW++LXRz76a1di15sS5zrv1vdzW87zPvrvyxdbO7uzNs8LuuNrM58zKwMWm5tfI6s3Nuva/sNu47N3T0ffGztDS7NvUy/O/2sbR7PDaurLFvqKVeKKSpI6gfLGjdnCpoHxxh6qBnZ2okJedgqyXfJSJoYWZzLvmyca00brMx6y5vdit0Lumxb7oyMSv2c3Eo7TIwcyvsLnMrqPGq8er28fJr8+3vdPGxr/Orc2vm9Cx2MTEq8fOzLnRvcfSqdav0LKt373MscfQycvUq8zTvNbC2KzntrLJs8+t18vIttrAq961yqTWvMOvn8bH0rrHydKt57O4yLnVu8+oxse+1siVwtrA7cLJsL34utC667/TyMb1sc677c7My+zArcmz5MLcx7Hat9O85Mrfvfe2urS14sjJx/K3vMKw1MDSx/exybvRtcbSyprSz5/MrKTSpLm9zKbW18vAx7zUyKzHvcattMS6xqTBztvRsq3Qqn6NeIxghn9apoaYgm5tbWiEqICYhINvqXiSnY6Zkm99b2+UsIOikH6joISZqo6mhHl6d3OYn6KMk3KbnoatnqKnkXWEeIKtpZmcp56Thnq4npyZtr6qpH6lraqlpaqWe36tn5yerLWmjMKxre22ybncx86wy8C+1sjSv8/J6rm617zps8Kn7LbPs8rB1NOk17TNrqXPxcqpxdLLwMequtHAwLrFqsG8mMmm0cnT1LHF1r6n0LzVos/KwrmX07zPw8HLzbHOsrbEsM+/yKnPuJ7VyIzAz7Xussa5rtu9yarQydDEv9O/yqvps9K46b62yrDitNXOwcbR2LHuvNe338XJvcDSy9PB2sbHyLK60NLTz97FzL7L1efQ0dHUwu/Rysu5+b3VyenC0r7K+c7GxPXR0LnE9sLXuvPCycHBpunRwO3Wyrf5wqzWvvbE0cb/xsy/xOjb0MfvvsfBxPXV1saoztS557zJxr3xtMnQ88as2br2yNbM79PJsr/0sdjI8cvCuNO429my7b/Wt8u3xNOu3sbY8czVu9y68MzQtsnAx7Gs0s3czrfP3MTI7s/qu+6/0dzrttbQ0/vZ78fq2sjP0PK+5uLuy9qy0bfh0rvxyee+r++22Nbyz9u97b3L09Tnw86/+buh+9js6eLIuNPQw8Dwz+q07rjEwrb0xNG9/9HOv/a70crE67jTz/LIutrbuOXMw+3L6MXB8rnOyu3O2sDM5NjKxe3Qz8z8vrrlzubW3r681cjStOmt16TixMWxmcDF2KXYwci0puykxKjQy7atmqWanJiTuNSz76+lyZXlwcifxsbMubrcwbunlqykpJulsbOiha+7s46Xp6iWgX2Mfpd1UI90nYSUc3qOeoyFln2WhYt4iIlbmXOVZ3CKgYl4fFeYfIldgHWGiWCUeI5uRkI1QTw4ODM3REE1Njc9PUE6ubOvsKmae1tHLAsEAQEAAAAA"
  },
  "slipstream": {
    "seconds": 213.33333,
    "wave": "a21eRW1sYmRjcnJdXk9WemBad25fWm9pZFZIdG5qXndpZFtLZoNtYX+AaW9zhIRwdVpmd2tndHlpYXF7YXFogX52ZXhva2tsyqKVkruhmpNhxp6YlcXKemVdzKeUmL6ho5ZhyqyZrM7QfHtyz62jmsivn5lq0KWnoMvVe2pj1aimndGwoKFs0lFEV6zPdJK35sbtw9Pd3Mi23LDhr9PV5sO74b3dtcjg4sfG1K3vx9vi4MO03Mng2eLf8tm53szZseHV6dy93s3sw8bh6N2737j/xMra49Tm3MThw9De2s222rXnstDV4ci54rzft8jg5sfG1Kvvx93i38O13czg2uDk9dfC3cnYst3U7eS/3cnsw8fe5tS14Lb/xMrb49Tl2tHfy73X79uy3rbivNHT7Nm36Mzrs77g7MrF1a/xyOLf5te94Mje08/Y7Nax3sLXsdnT6dS23cjxwMfa5dS537X6u8LS5dbh2Lfi2bbj4LnS17za0afX49i84c7Ty8Dl17nW17rU0bHX2cjD38P817/g5cjR1cHV0LjS6NSm4s/UyLbe48HN5sHb0bXX6OPZ0Lvt3LDj4LrT173Z0KfW49u54c7TycHk1rvZ17vSzLLW18vF4cT+1L/g4cfW1cfR0rTQ6Nai4s3Xxbjc5cLI35XF2LTR6OHIo5aNgZGUoo5fkKGTgZiSk4Z0rKeTj6uam5Rmsp6UjK2rkYd2tLicobKiqaSHraGjrMK2mJ6Hv62Ur8Sxp7V1srGpo7u5nKyGv6mbmbuoqpxnvLSqmszDp5mDxby9t8DFu7uLr4N+gpvDnqyv4sXj3Lbe5L7P173PzavI79ex3uTKzcHlzrnd3L7Z2rPT5Nvcz7/X267h2MPc3cHM0qrK7tes39LFz7jg3L7M1L3P2rXj2s7I3sb61r/f4MjT1cnP0bzO79ap4OPRx8nm1MTV3MjY27jZ5t7X2bfn3bbi17fK5LXXzrDQ6Nii3NPLzMDkzbrK17bX0rTY2cfC4cT62r/f5MbR18jVz7fR7NKn4eTWx875z8TX3sjX3brv5OHY2bPo373e17XH5rXazq7P5dai4NDOyMTtybvM3LbY0bfs2crF4br51rvd6MDM28DUzqzK6dWr4OXPxsn3zrze3sHW1bPr59vl0bDl3bDf1rHI5bHax6PL5Nif3s7IxLXv0bfJzVy50q/l08O1tMKvt620qbF7vLmds6qzrbODr72prLa1rbR5qr2xr6GvpKp/s6qelqWhpZVdrrWhl6Wkm5husqikpqelra9et7SxrL2trLVi2M2/x8+9wryLysm11NnZuL6K1Mu3ytPFvL2Iy9PCydnQsLqPz7qurNS1uqpqycK0r9rNqaN53MTFydXIzcebyJSJlKrTprC4t6qmo6Sin515t6ihop+Vem5qsq2lo6mioJ1ntLCgpqadfXtcu6+pobCjp6V7t6yioamkeWRlt7W6pqalrbF0urCora+ifop83KOjocumrZ1u2LSmsuLcfXRu2rGwqNizpqhz3LOprdTlfXx827PVoKC32LZ63bLRqKXqtY5k2bLcp52rzrlq01GsVU7UsJe37rzwr9Lg087A2sDsuMXY3My13KTnss/k2bzM1svfzrrf4dS33dLxwdjj6dXN18vXyczW5tvB3dH/uc7o7Ni7387qz77b59vj4cDqrdjj2dG83sXzt8fb38m63Kjtts3h277O3MHd07vi49223cvrwdjj7NPM19PRv8bR3Ne42crzu8bd5ta5177fzLzO4s7f0sfaq8rJ3NfF0Lbet7vE2NC6zLrZrsHM1cKzxr7S0avE2ci4v6i+m6WjuZuItpi5m5iwkXZos52ykJ6WuKZwrFmPfHKwlYyWvY+PhYJvaVRpUEw/SkpJSUhHQzIYCgUCAQEAAAAAAAAAAAAA"
  },
  "tidal-glass": {
    "seconds": 232.25806,
    "wave": "kx5Cjk40jVQ5jj8qmihKilVCjkMxkD4upGdkjGlGk101kl4+p2J4nHFLl2A1lWs/p6OasYmAmaaGpKSKrKmXqaGPmKOPqKKMq6ibqZSIl6mPr6eUtK2ntKqXoaqVsbCYsMOu0amZr8ewt8WnsMOqurair82yysSuvtbCxbGlssmz0M62wMOwycKut8+uztWyw9m94K/Dxda4w9+uxNy5zce6vdTAysW44OC149a/3ezC3vCs4efJ3ezTxe7Qwv+yvtW4zuPAudOs0NGvxdfDy9G7w9y81tOxyOHDy8jNv9a348qz0NG3z8u4u9u+1t+uyda7zuq6v96x0uCvyM6+zNC/x9mv1cu9ydi64NLJxdPAxsaxzdLByce6w9S53O6wxNnAzN/Lu9C6z9uuye3AztTEweXK0Na3zezGy9PPvOa32d+z1OrEzcnHvNi/2e2uyePGz+vQwdu30uOyzd/A0dLIwuPGztPG4fW97d/K3uu70uOw5OrR2ejWyPjS2f+pyce147m91sai5Mmw1sy13sW218aw6bq21uS738bOy9jD2dW12t665cPH1cTE29C/2NS72L3T0c+63ta01May4M68zNKv4cC509W25NG609O45d270uDM48G51tjD5eXKxcW64by81Mq639LB09Ox5cvB08yx6sO93NvD3dTPydrF2Ne81t3D3MXQ1tbC0c6z0em/prKlqMPEqca0rsq/tbG0qLGsqtCtt9Gvmbqsubyxmcq6tta/rqiqor21rdSxzNjCnq2tnLmtncC10+C8mbOynbWooNG/1OO1nb26qbarqte+v9C5rrTGoLbGtsW40OzEsLq0qczNrtC3zs3Fs6e8v6yxprqe0cbDqrKtuLC/l7Sty8TDtJ6vtLm3qpuP39K/ua6+z8m9qcmlzMHEvK7Axae4tquS6sfAs7S4xce6obSm5MzEubTDv8O1sK6s7Nq6uanFv7Wxpp+V/tu7yLfD1Ma1v7uk5cC/1LW33bG1x7CK3t6839S018W8ubx/0sat37S6zcio48i31M6x3MG8xsGz4su619LK4sjZzNG6296/3N7F5MnC09rD09XC1cy747691Ny74c+zz9O34c7Jz9C66Ma62Nq55NnB0dHO2t272eXU4b+72N2+6d3ExMTD3LrBzNi639G7y9+738vSycW148u709/H29HZx9vH2ezB1+LV4s3DzeLD29jP1M244Ly/1N2549CyzNO44M7I0M685sa42Ne649XA0c/K3Nq+2uPa48G72ODA6OPI1urKms/Sxs/AsNTGyeTDncjJyMvQu+a1zt3Do9fC0NrHtObHz9vKmNnHzdbGt9W8zcGYiZKPkJycg3M4ubiXiYmJoZmapHY8vcWokY6HlJSEkIpsq7Gqn4WKhZGQkJ921MCrh36DhLSrt6BA1cq1fn+Zkamqqp830sHEhnySjbO8radEyMWxmXaOkKq6qp45zb+ifoKFf7etvKJI0NC3gHqbibi0urND2de1k35+j762waxR0MnBnWyGjb2/xLBF4eC14MnA2dnA2tm42NfJ39G+3d3D4MW85u3B19/E3+/C7um43+jQ2OnTxvTMwv+yvNm21ty9v9Gy1detxtTE0NHDx9y42NK0yN++zMfIvtm14M+wz9C4zcu5vd6609yvze3DzeTOvtq30uKuzOPB29LEw+LFzNC+ze+849LOt9jBvcyyzePFyMnHx93B4O+1xti+0N/Pu8600NqqxOm2yM3Eu93AxtCpweLBvs7NrtmxzNOnztu8xbm+wcS11duhr8qxyaCyrM6ipsOVpsmrq7SpncO2rayTysWfm46LnZySpqBfyLCuk5GTi5qkmqF50Lernpuxf4ySpoeOlZONeXB3KgoBAQEAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
  },
  "night-bus": {
    "seconds": 217.14285,
    "wave": "jnBqd3JzbnyAbYF2bWR4iIRtUYF0gH11ZGOLi4JseWtug4KEbXu4lauXlpSQqZN+qq2MiqeekW2Uu6GpuJ+dorOZjZ+ok5e9o5p4v8uhrK+7bn+cva+D17WYkJCmnsu+kr6vyKzAv2S3ubWex7qtxKTmtqytzLeQsbSaoqfSpsmdebyq57SvsaGztO2bdtqu5rDYs6e2tfHHwsG01IqpsNKlj+urxK2iva/rs8PAu8y31bl208PK2cO9vd2q9MDIzMy1mr+vvLTI6cvPlp7UtPrHvbS108rfl7Lhtd7H2Lerw8Lzu8bAw/iPw9bXu5T/rO2AtMu39LTSvcnzr+mMqbXPvs/ztdHEuvWwt6/o3orbscSyyufH9pvDurf4usS05vDU65jPw6zjwPyzuqTH/b+/uOXTgsTQv5Oe9K3vp7C/ru+1zcbqzqXifta9y7nq7rTYnbr0vNLQ4ruk1qq2r9/PxvOe18Cc/ca7xe3MwtyGzr7bxNL5q76Q5NPExbjdnNrFyYau9ca34bG7qtfgwb7D3KK529Gyz9S73Oy7usTZwbrNztyRy6unf7TnvK/roLm738C6t7nZoLW977rivK3J66rrm+Ozx9K65rW6tMKBwN243+ekwLbgtsK4vuKr28fHwNvQ0t/burXK46+5xcrYwLWkjXe27KrpxajAsOqstLex2JOgstG605+gyayTsn+Po56TkImMlZ7ClpOjj4+cjXQulKigpZiXlZ2nyrK/vKWapKd5N6Ovo5ygl5qjvMezqrGbm6Wbdi6ovbCiqKusobm8qZ68qqm2rW8r6rXJubTfzsTMoHrN8bDwvMK2q+e2ubel4rbdy7nG27/X7MW4rM/otMfc3b7RtKqKaMHltOqht7O28LS+utPKt7jbvqzktcjquv+st+m+xLvfuNDGx5uA1tC87bSpqJ3ts8O81aek5syvxNjD3uS+w6bC7r3E1tWcvLq2e4jf0qTtsrCb1O+wuLrUkaXB0LPcv7Wx8aHYrNLR18m+447VydOJnerItOOmrqHg0bS5uN1y3NjVtMzPr+HoxLjA68DFuc/bmL7AonyY2rys5ZetmdvWuL+61428xdOs8MCt3uSg+7vlr8fPvuC+x8bCesDlweraq7+q577Bs7TprOeq+8jc2NTs4cHH1eGnxb3l08rHq6mBxeas4sa0y7buwcC0s+SltrzlyeO90ejdq+qN4LnGv7Xew8LNvILJ3rfwy6zGuu27zbq04bnw48rE1L3n7sSpw8jnx9O5w93Zw6WRfc7Ttvqws8ep57jAwKPgmbDFwqrWm67co6WwcJuckI2De32MtZ+Jj5OOjbaXWCyOlZSRg5CLlrKllJKUjJSnl1somJSPmY2LkYq0q5yLk4WZnpBYJp+elpmRhJCVuMCqn6CgnoqARiKinamSkpecmoGAjaiJhpGKknRWvaOwnp+dn7CbgLC5mKClloiEcb+nw7KrsL/Eo5umupykv7aXf5nWvMPGsbO5zrG5vL6vqsexrJHezsnKvfCRir7JsJHjubDhfbSh4crE2MX1udDAadfM07Ti9b7Xq+rOwdPM5ZfKurDAvumm+dh8z7Dxz9C3r+qw4LeH2s7Zuf/npcS088DBx7/yiMC64cOY8bj9v6nXvvSpuczB7a3atoLUzrnI592yz6z3rq2t1OWHxbip0LznuPTJgNuw+rCwrq/wufKgmeOt4b39w6HNtfDBxb+1yoyuvs2fleymzqeUuqXrssS5tcCv3aeutLrA2r+s17+i87DHssavk7qjqpi02bm+iK2+meC8uKKhqrPFi6+9qcO2uKyiiaXMr7O6q6qjtJmAd6WEiJF/iGxJpqafo5aRlZmKjICSfXt1dYRyUpmOgX5yeHp9eHh4dmJjaHpgXltgY2VhNRoNBwMCAQEAAAAAAAAA"
  },
  "borrowed-light": {
    "seconds": 210.90908,
    "wave": "m7SceYeQgpOQfHxHY4mPhXWAmHl2l5SEY7GdkX6Lg4+Xn35dM3aZmIyNiXx9g5GBeNHTxsy6w8/HwLS1fVfXzcrQt8S8yr2yvp/Rz8Tav8TVwczUvV+qy9bNyszIsti6ucG1+MCw4+Lksoju74ux4cjM1byQ5KHI9L7pvPHI1cy1zbTMyOhutuS6ztal5b7Rzc3GlNzgxsfs99K45r3kqaToztPpnbvcruHqv+7t08Tzyc/Vr+3J8qmd6t7U197UwOPc28Pf+sXC47r0p5z13ry6sO3TxdCf0rvB3MvOx/m/2eCmzq+d9uKiut3MzMXC38TS17Xamdjm19Pw2+G3q/HfpMrhwdzaw530uNTYv9ys8eDh3NLQqdfX66a65sTTzsHqxvHP492/99vGuO7ru6DqveKrtu/K1NGuvNyYzeml5erTw+q+y76c4rbfr7TozsXD2M6827/Xqcrw08vywPjDuOzbvsGo6NzN26jpzdHZudbE8dLT4a3bvK/46KO+4dbUztHs09fZuefC6ebHvefp6LSS+/2ctubKw9q8q92l4dXN4bL+y9zdw8iz6cvzm6zqwdjWp+XK2tTRt5vh3s/f6//ey/PC6r+m6djR57XV2rz03szj8OPW98Pbz9Hzz++ym+vozNftz8Dm3ubO07jOvLm3ysXOwZ2nlWm33dS1r7+9s520wXSh0tS+pr+8vqigtpeR1Ne9tri2w7eTrJx9udO9wbnVvdu4sZyLi8TXvLa+xbm6x82US8rBvLDCxqWwr8aohLLryq3EzMG7q8LIoqbt58HHxb3TvM3Fkl2w59DBu9LLtcvSz6zF3MbLw9LKwa65355awvDXysrJvsuzzca159G5/73Q3aPd7rjv0dXd4Ma047vs0tnDvfnHwezA+LvfvOyfsP/J4NfQ5s277MXm2tP5tKnvvOW7otboc+7ivdb0pJfTp+jQxaK88ryw5Oy/oti94Jjm9MPL3p3fxKft0rWc4s/S8OrT4bXO0Mzjuube5sm7yNa39Mqvk/jH0u3K57jRytjjueruz8rU6MzO5c7nxdD5xLnoqczfpLnvmPTXw9Lju4fHwOa4z5Cw9MHK5c7qpc3G+oa68cTKzrHlvMLtrtGcvu3eyfnN38nN6N2K8eTU2uOuyNi/88vOud7gzNLk9cbB3cnbrdXz0trXrO3Nq+ryxtLj59TFxcbQybm5q5dQx/PJy8XS0tTGr8qf0NvTxsjzycW1t6mhWtjfy9fM1s7Pu7rVitzp0OXKzdTZ3tu8ebPj8MrW2unG17y70Zzi1NDe5tnQydfXqIDC2d7ax9PayNG22M/C49rB19bm09jM1KBzyevT4rvRzcDX1961tuXh0tza0cDUwuWocdTc2tvH2NDG38fNxuXd5uzX7uPD2dXb277Z4e7RvNfUzdfh0qLM4ODfxee21L/c16bB3uTQz+fZ097B4siy38LD7qPbz6zM4Z/hzcLd6L6axrrlvsuhp/DYx/fY553axeuOvPjEz82238W/5cjgnsv41OPq2O65zOrg1Nzjve3VwJn6xeTgyZ7g89TY9ejArOLC6rXn8NDY0ubZ1cDo68TJ+cXG68/W7qHb1MPtvOnh6MqvsLrM7dKno/PVyfXB9rLMxeTDufLhzbnG2czO5K3ZnL34yM7xuOzOrNTmn+XVx+LfxaHhx+PA1qmr597Q/9nap9TU55nj7MjWytXx0Mbh3Ny8zuK7qtu/266mzdG6xtu33d2Uk7SZ5Mivjt/VsM/M4MDEzLnklcblycO8ucyxmOzDn6DG3b6qt8u8saaminNDpcXKu7C6oLSsnauXsOGxo7OwtLCgt45WYbC8u7OnspypsYqgkLfV1MjDzrTBy52biKa3p4usnHw+HBIJBAIBAQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
  },
  "magnetic-north": {
    "seconds": 229.56521,
    "wave": "r2WdiVqydFyxTYykaKWEXrdmXLdOnZ5ornhZvGVcukuokmazcla/ZJ2pTLKdkMGHk8yPwqVLvpSKwpGTzJLMok/HmZbLlrG7kMuVV82ejdKYuKyWzY1V1JGPzZ7LopvgcUvWj8G6ndign+JsSNuQyLOj4J6d6l5B4pbRpqXomKDwW7/EuuCcw+OqtPSv26615aW65Kyz97XeorzqqrXkrurAtuOav++oreay97PM55235ais4bDto7Tkna3tqNO2sPGdu+afsOyl2K6z9JC15a6u67Lfobr/vr/ar+DBtuGYt/WysuOr5LG0456896uv5KPppLbipav1q9W3seudsOSir/y607S7557A36ar9bfdn7ntnbHgpeW/uN+Vue6mruCw6bO64prI66ql4bv6pM/esLbeuNTAvfGe0eKwtt+717DH+Z7B4q+05Ljbp8X0qMfkuObCr+Ofv/+zw+W027LA3ay87Lu53r7npbjctbH1stS/uuSbvty1su/E1LLC75iy5K+2+8XbprfutbTjsebFxN6Zw+yutdy77LXE4aG87Z6z3rLqqb3isLfsrdPAtPifydqsseyx2667753N37ex6rHapMPzrbjiqdy/stibx++9uuO25LKvm57Kp6qklZSAd4eEfHiCYFiDjoN9e3uKh3p0dJybh4SZfZCMjW9znLCSioqIn5KYfX2TioCWi32Ag39bfIyRfYiLg5B/hmOhsJ+TqpqWsqiWjpy6r6Kpopq5rKWTyJaOyKXNmKPWknvOm7q0qdKZsN2XctSkvq+52Kan8Z91u66zq8Cvubi9qcbLsuGdxeO0vO+52bC/66a73rGw9LLfobrpnrzbvuLEvN+ewfGrq+O79rXN2qC/47Sr47rxrMTitL7jtNLCtfSiuOeor+er2K/L9KrE4ri37rLgr77/usjlq9fBu96ZufavsOCu5a+u3p628q2236/oo7Xiq7H0r9i5uuudueW4r/3E17O17J6/5Kek9rLinr3srKrkperDt+Catu2eruCv67S44pnB7aKj46j7psbdo67utda+vfOawOamqe+q3a6w9pzC5qWv8K3jpLv6qrXosOPEseKauv65xOC10rHF4au8/a6w5Lvdp8LgrL37stfCuOKfxd+qufS337S65qXJ5bm6/cjdrcPlr7XjtufHt+KixOytseS/6rWx46zD6qWx4rTxp7zks8TprNrDy/qkxuG8t+jD2bPC9Zq367av67Tkr8j1oL3ouuDCt+Cdu/iprua74bKzoKnCsc/Bs7CjpK6nrLGicWSsr6OfpZWarZlvgrKhkY2cn52TnW2Qr5mjj5e0pJqUaIWflYiRh5eVlXx7epahmJOglJiPhWmotZWRn62gpqCgj6uoqq2ip6ueoJx/06+kzsDUqbTnm43Xt8bDvNyiu/KXhOCv07fE6Lqt+p95z7TAtNHDvcbLtsvFruudv+ayr/K32a3D6pu/4Kay9a7go7Lpn6zhsuLHv+Gjwfamq+Su9bfF2J2766+x4LjnqM7av7vsuM/Bue+iwuOxueaq1LDA7aDD4LC09LLgqs7/wcnetNPJvuScyfm8xuKx2rTD46fJ+K+z5Lfipbzhw77zvdnCxO+hs+mxuP3A3LHB5aHI4quy8rbhocjup7DitejAsOSct/Gss+C67bDI4py/86Sl5r74qsncsK7ts9bBtvOdvemkru6q2quv9Je/46us7afdobb1qq7kt93BuKB0waq3ydqX0bWp3Zqd51xD25XNo6TZk6DeWqy9lMacoNWSkthWtKuPxJmPzZKL0FSvmW20dl+6baOuZqyOba9kXrRrqJpmq4trrHNzr2+okHGog2enc29kb21wcImSiX57i517a2FjaHyBZm5BGQoEAgEBAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
  },
  "relay-theory": {
    "seconds": 217.04348,
    "wave": "YmVcZF5dX05ZXVtncUhubGVVXVZmXWFcZ21fUHl2bWVpZ256bV5pbmZCfH5nZnBhZn9WZ21zacyltsawwKOXlrbGrKl9266rwq+xtrPJtMrDrGfixsLVrKl76e+uqMCtic7BtN605K7E9K/qwOT90L66vurumZe51Na0t/W0utTdsd2/iuCo4NGN7bqy0avGsfKt7+i5tJ+54cLpsei1ucfZ5trU3/fBuMC96Hqit9TFnLKL/7632onC1Z/0tdHXotnTxMi/ucnjwPiws862q9q2wePUzrCT/bbe1976sK68xfO3o5O347m3qvayvOm2t8+qdvXb0sR99sLAz67Cl/zdy+2rto7a18jume+xq+Ky6d3f9MvUv9PD4ZGavOHQnbf0ucKz2KPSz5P/odfZlOizx8a9x7Tqq/mytMWpsda95sfkwLaO+dnf2ev1uLDTveaoo6bR66K5kPe0y+qPz9Cu6cLa1rBL+bbFwLu/3NPmvuCpuKztytfljvC7uuGr3tff9LDCvbPkxpyPw+S+r7D3uMO80sHitI3809bGjfGzwty7zbHtqfq7ybmgvd3I5KPtt7Diy9rF2N3vu7zLyuF7q8DY4pq94ta4zOF60dGq9LfX3KbfwbbHwcK77Lrvsemxt7Taws3l287Fp+Kq7Lqjo7acoZ+Uj46Rm5ORkm2kn5ePjpWIlIyHg4iAWpqZgoV+hWeikXyFholVkKeTfIaJh5OEiomKkn+dk4mci46NioiZiouWjZ6ajYiUjZyUj5Shh32mm5GUkJKSrZ+fjJ6vlqOtu6Wco563pJqpqsWl+cu0wsLAy6HT0tHQs4//t8zUi8nQ3urA4rqimtO9jMfL7pq59Km4v9P2zcbg0cziv6K43c/dyOe3v3/TycW0kuW74Lee97PC36y9w/GO+t3HtoSz4aO7s+6it97f3bCx6fjQ6t2c8bK5rs3Sv96x9cGSwcTAw6LeuOXYt+fWutXRetLktv6v1bespNG1ebvd1aCk86y2yN75r8HixdvHvYq71cTVu/G3qb22vcatk+Xbz6SV/rDP35O6wevgztu3uXW545G1uOGTt+TA5aGt8Mq/4sN1452GmMO6lLOKo5WQkY6UhoeZmpSFe4qqmJyOnomjr6CRmKCGobSdpqCnmqinqaWtr5GRwLiwrLKTt7qisLa+oPLPuvOyyru85sjkzrhw+dDd7bjD19rsue22vJ3fwL/mqO2zxPGy4MXP9sDG1c3NzMK2v87T8NLy0de/5MrOu7fn48/Em/y2xOG9xa/0ut3kxcaVydS78bjlocTy0b/XydL4ydHSu92az7zW2cfh3tW1m8DM2cOU57Dfxrjvw7rp0qnI7JvytNTZrLDYwXfI4MGvs+6w4rjV98bE6Lnmwb+gzOPF4rr3tcTFx8zjpuDW3c26kv2619SQyMXa4tXgtaZW1daLx8nunsH5q7zKuvnDzeHImu/FpbPg0tfS8cO8jNTa1KyQ68Djy7D5sMzpy7/D+Y/32dS8j7n0rLrE56m/w+zfxL3U+sDd2LDvtsO10eXB4Lr5zqfdzsXFqPC03Nmx6NjN4tKM0OLE97fbsK+y58SYvvDZrMD5pcnIxvXGy+zL8sq8o77d3ezK/q++w7zVyaGS5d7Supr2sNLdn7q57s7f2NGxcrXjkcO26pS048nisLrd9sPl45v0vLzAztnb0uzQx4rPy827kPS62day97i/1MHF0e6d+KLetpa157qI1Nu/t7P5qca+zu3N1Oqu88LKlMfjwdi1xsaqpKKkdsCjqZ6Yq221sp6foJCbvpWNjZafiKyknYqRi4+UkI+MhoqDnIyQgYV5j5J8d3yEgniQh3R1eHl5f3tkeWppTUxWVlhfUy0XCwYDAgEBAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
  },
  "arcade-romance": {
    "seconds": 219.66102,
    "wave": "omVamGdVmoRNRp1kXqRiU6B2XGmoWUeoWV27mYx+uIdyun+HpoiOeMOAhr2EjLd+jG/NlpbNiYm8oI5rzIOEw4CPxqiJh8idl8F4pdKckprbj7XdfMHSrbeo05yI17mpzZzAwc2i3cKF28mgpJThoZHWjbPPo6CP4ZuY2pea1JGlgu6UkuKRouKYn3bdp57XnaLdqaea25ym2IO02qyxsuSilNluptalqInVp5Hhi6DVpZ6k1rSd6I2p2rGgt+u2seWE09qtoI3iranYmbrJpLPRz9O+0pGe5J2jet6qotikntulnZPZnKbSfK7jrp+b5Z+f6Gez1JyykNynleGPptanl63Vp5zmkLbdpqGU3p2N3n+v0KKhiuOdmNmpoOehuYHsmaHnj7LlpsKk6MOv1qea3Mi7kNq1q+B9xMuf1qjRqcn6f8jZnbyg6K2f5LG236miws6so+6YrNelsb3rubPUkcnnsJ+c3sOs5qK52KS3rO3HvtSWqPyzx6/Yt67hp7PfubGp6KnQ34PI4rSzod2qzPB1zduowLfdqpzcu7rfqru9y63Mx5rfxJi0vvfMt9iN0easnZfhs7HincTatrOT8KaQ1p248a7LqOXCrO+fm9S2w5bqt63egbfwsM291aW973XR1bHFruSypuausd6totTNsKjnl7DblavJ8sCw2IHH46+roN+2qeqjvdehus3Hvq+Wg212dFppgXFZgWJtloBnc351gXhaeoN3XmKefW97amd/c3NNjHhpmoiEjYRdkn2HcJ19cZuVhXaIcGiGdICOfn5VqYN1j4N/iHiDWKd1aqyJk8CcmaWVp5+meoimurmPopPFnX6kyqy3m92akNtrpNS0pIrVoZXZiqXTm5md3qmg64Ki4J+hk+aVieRyqdaknJDipKPRoZvOkrqK5bO43Jiv5arMo+W3sOSgseC5s6nhrNTRicLkt66p3anG63/U3KvAtuOvnty5ueGsycbJs9PPnuPMmbXC3tO24YvJ67CmkuKztOGendCjsJnzqZLUm7D/sMqi5L+q7qWe2bW2neq3tcyKuPGzxrfUqLT9gtPbqMqn5a+a5aqw4qioxNGzouqNsdi2pbbevrndi87jqaiY48Os45/H1aaxx9DXxsOPs/KpzZzbwqnlpp/gubWg46G90YK167Gvi9uxvPh6zM+dw6fmoZfdsMLiprG/z62w74K3sJOCcoVmbH50fId6gVWigXeNgX+GcoBUm3NpqIGRvpOZqY+inphwfqa6roeSk76ccpu2lqSjuoJ5kH51j4WHWJt6abONdpaEb4yAi22gdW2soYx8l3R6j3uInIiJXbSVlq2Nc6ePoVXNl33flbPuuM6i5MC14qmx4Lqzpemr0M6Pzemrs6/fqsjth9DSrcC25q6l3La94qzMs+Cz2Myd5M+ZtcPuybPii9fksrWY4rat5Zyyz5+unPKukdagtP+pzqrmyK3xpqTVt7Sf7bm0y4y376/Ls9OyuPaDxtu0vbHfsJvks7TosabM47yy8Zaz4p2v0N+7t9mMy9+xpZ/au7HkocjRpbbbztbEyZS+/6TNo9jLsOqypti5t6fuo8bYh8Dpua+J3LXF+nXJ2Z/Oq+2moNu3v+KturbQrLj1ks/PrK/B6Lmx34jF4ayxm+qtsOqtzNiwxJX0raLlm8TuscCq5cez5aOr38S4p+vDst6GyNCu3bjSsMDweM7UmtKs47Gd47Cz3qqkydOspOmSqdals8Lpv7TXkMzkrZ2h3bi64KC4yJ6lquC6r5uXkn+JaXiJdE+DdnyNi3mGhXmOf2xNe3xobpB8b2Z6YHx+UmB3c15+hnd5g22IdGpedmtshZ2SiIJ6kImCiXd9cHR3dXd1bmVHGw0GAwEBAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
  },
  "sunward": {
    "seconds": 236.61971,
    "wave": "eHBIU2xXV2BZXnF2WD9OWUlGWl1sd2RNXmJXPmJkZoVuVVNOZU9UZGfOweBty9m634jG3LCv08Lho7/ZvORvydy65IrH4bWp2MLRprDNu9luxNG+2o7K4LO/0crisrfNv9l5z9G+1JHO17O80b/ZmcnWw+Rzy9LD5J7ez9C668zmvr/sx+eozeXN2KTP5sW60s/uvcTcx++a0NrI6qXR0ca83snTz77tx+uXy+zJ5KfQ58e7z8vkwsLOyO6l0t7H763L5Me91tLbyLjh3tud5OvG6KfM8Me64s/sysHSxuuoytHS6aTa3c2u58/hw7nm1tei19/G0aPe78O34s3ww8Pg0+6h2dHT4rDQ0My/6c/kw73uw+W21NTT163c29XVy+Xu49Te3fTF2N7W5sTfz+XA2NzP3tbM5di4293i3s/b6NjE4t/Tz9fM5/Gy8d/f68Hm4OTP4uPc2tbO4tDa1M/a3KvY5NnJ4dXW2srV09XO7Mbp77nq39vV7tng2NDf3dTQ59fb0dHh0tzP1t3h3NPa3O7C3eDj07vcy+a+7Ovk09rp5eHM6uHk28Hc0N7N2dDYztHQ0+qy2t3k3MHhtK6yusvPzJ2HpY+jh6aopsqcoZ24inqOoam6u3uFrpulk6CknMyjgZeeppudl53Hm4qhkaSNl6ypuLOZg6WhkYaup5+wm4iylHl+maGSzJ9+k5aimJuPos2mk6mWppabxrjDqKOYu6CRj6KuocmLj6eusqSpq6PNrJWjmrGopp6sya+hpq2kpaC7uMPAta6uuaqTqrawyKSRsb6bka+mr9S5mKKVtKunnK/Iw7mpwbexrcbIvcuypb63oJazq7nNnquqvLixrLWszLuyqqjIrbWjrcbMva7CvbehxrzN0LnJq823lLqyvtSiuLLE0JC4vrvY0bSlptOuz7W37tTB8eDs1b7t3+yn2/Td+afe+tPA9uv+0Mb34fyj4/jh+Kzd7+i/6+Hr1sT04fKs4u7q78fi7efO9tvy2tvs3vfB5vXo/Mfi8+XN7+HNyLvMyN7L8ufo6Mre7N/M5NXq2NPU5tnJ4srk1bPn1N/C2+Xb28vq2+bD4M3cz8vj7u3S2+Ds5NXj7erE5Nbj1cXmzOHN0Nfazs/k3eHR39Ln08jR0Ojhyefu6djb3vHH39/Y6MLg0+TD1+LO39rI4Nm+4Nvj2tXb6tfH5N7S19/O6vO18t3i7svl4O3O3uPg4t3K5tLh1c3a3a/Y5trN5ePb3tPg4NG089/b6Mr/z9LJ39/V3t/V59e61OTf383n5dLW1uHt49je3O7I397m0bjhx+LR5f/Q2tPY4NHN4Mjx3cPU09fM3NnR1tbR1OnD29zn2MXh3OHOxe3S2NPk/9HK1N3f1dTj2N/O0M/nyODd7Oaw3tXm8MPl3N7C6d7k3s3L29DN5uT7z9Pg2eDN0tvO7erZ1NjG39bd0cvc1dDM6NXd5czS38C+wtTH2tT06u7W3uDt1tLg3+jC6s3j2srjyevOyO3S2NDj4dne2uXd4MvgzNfY0Pnr19zf2ufJ69vv6MHm1+Xby9fQ39TM5OC01uPl4tzb1+jU2NrS6ODN6t64/N7d8MXe3uPR3+PR3cPZ4M7W3sfq1cbb2+fP39vu2Mne4tGz3Mv46rLk39rL4ujf5s/l5NnD7MzW1Nbe0uDcz9Xm1+Dg4uHD4ebhz8Xl3OHC78/uur/qzOaz1ejQ1q3M5Me+0s7rwMrXze2o1dzV7abV1cq93sjW0b/tx+qZzu3I6KfM6cm+0c3lwcLNyO6m0t7H7qzL4cXA1c2he2qGp6eOa1BwfWtwdGtygHFeW11qXVJrcHR7X1FkaGtHc2drgmxOW11fVmFXqdDHvbm8vb2oprCjjZGHjEsnEQgEAgEAAAAAAAAAAAAAAAAAAAAAAAAA"
  },
  "salt-lanterns": {
    "seconds": 223.38615,
    "wave": "d2pqlqmiqI6JhY6QlJGQgXmBnaeXfYmOhIGnp5GOk5GKgYKAlJeXk5KOjoeIk5qXsMWzr7qaiLCvq7OVhqadoamOhpWoj5mwpqSVjo2VloyXiqB/i5ySnJKSv7Gpp7Srt6vGp7HFsZ7DuLmisaywjsKwtsbAua6zuqywxrKV27Ous6ipqIuV167CwMe5ua2qvsTIsLW9tb++z7eDg8TAttTFtLC82p7C16+c+qK8vrnBrZzetr2+tKitr8iissejd7DIs7Gnt59m2L20y7m4uLuylsLZmIzlpbK4prKHh96/tb28wsK+u43GypqGqKq4ucuumW+PuKrCzae7suWutM2UvumjsbCqqISn6b7IxLbJwLbiqr3Vn7S83be6sNKaz93M1cPKvLnGubXPxKP5r7q6wMazlOG0wc7JyMC7taLY07aRyca7vdi6roTf0tXL1bXBxNKk1Nid/bezw7i0tJrjw77HzMS4wNa0ydq2n6/QtL23xaKI68rZ0r67v8C7wdvSk+Ssr7jCr6p54K+7wb3Cvr65qt7bpJWyvcjB07mdiL66xK/Vu8Lx6LbYuJrwq6+7xrKPquzCvsm/vrq13ajT5qzSudu4t87Em9/Kz8/FxMrFyqzD367n1cC8uMHKoM/Ny8nCu8O4vZ3M2q2ZwLm/vOq5noPczMnLzrTAtNO02LWf7rGwu767m3fvuMjN07+7vOG61NWUt7Hmu7bNppbryr3VxMTJwLmp2Mqi97C6usK5pKjus8O/186/yrjAw+SlwqDGydjDuaaewKbE267IvOO9tMOS3rGws6ukmbCvuL6xwKWkqJ6NqZyXjJislJejnpGZopq0spuyopOIpZOJqqmUlZmdln+Yqo2z0LauvJCWta6loJGex7C/uJqUraC2sqKmqImRmpCKq6iUnLGqlY6mnJ66rqqtqoulq7KelZiiqrCni4WnqY64u6mol5qjsJGVypetop2MkJGwrLzGwLa3oIzCvaO0lrXBvr+5oHuanqTFq8OsrbOopqrNu6+nqqGWpdrEtcHKrLbZvazToJCw1bW7tLSf0cay2rq7xbO4r7nmo9/AssS3zKae7bTMy9nXxcKt1+nDqMm6z8nfx6qtz9Pbz8q/vtuhw+up4Ni8ws3DxK7wu7LG1cLNztm42L6o6MrGvrnDqqrswNXXx8rCzrC92KPjwrvHstG1ree6wcHV2MbI1cbb0LLfs8PP1sGnlLPE09HHv87Vvb3isfK9v8LGwLDN6rzS3dLTx9PIvO7LrOHpvsPHzKrtzs/V4NLHyse16Nm1/LTJwcbWr6DpyNre28HM1MLe/7W71MXN29HPyMjhzdrXtMDF2Z+65KL3w7bPw9OkpOO8yNDBwsi/0rroxKLA3s+7ysawtvDN08zGzdLJw7ruwp3/uMfOwMm3nujG2tPiyc3GxdPhvrfUwMnG3satpsG31MXZztTpyrPqs6L/uLe7t73CufbGycjOtrfa1sPtt7DY37zBusmtk+vQ1M3Rw7y1wKTay6/0rLHJt8qveOXBy9LKw7nNzNDH3KGsq8PEz9K4nMTVxdbQysC+3auy5rCh/6+4tbq4k3Huvcm9xcK0w+Oq1d2koZbgq7qts4XMzcHPubC2tLaZsOWyhemes762sKRx2rXEvr3MsrK4sNfVsIaalLuxwrepe5G7prm2w7O1rtyfxbiS07Get52amJN7uK6pur28vK2WjrK0t5SIoKypt6WWca+8p6vHw7q3tIyrtrawv7O4sKysppiIjZJ2mMezo6eWiJ2jjZ+RfZKOkbGNj5uTinWFuaGIgXmPi4KChISRg4CMkauQgp6qnYqGiYOMgod7h4h5fop8cWdmY15dY11fV2JfWVdXUl1XOC0sJx0aERAPDAsKBwUFBAQEAgICAgIBAQEBAQEAAAAAAAAA"
  }
};

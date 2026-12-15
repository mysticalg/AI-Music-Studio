// Phase Lines rendered in Mutagen 0.4.1. Each waveform has 1440 8-bit amplitudes, encoded as Base64.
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
    "wave": "dS0oKjYwLSpASR8yKicjRjtkXkJfYUhWQVpFQTM4RzE0LS8xNzQtMi4zMDYyNzAvMT9DOzRTTUFrYVI+NUBTRTxFYE5BPjt6Qzk4QT9LOjZVKj5GRC9UTVxhYFteSFZMZ1JWRlBodGFjc7CF6ZiMuJu1wqyTrp+Hx4qtqqyT8KG/iZKntbKHqaLPoJFsqLGH6Ii2jb2LuK+Pp5u+i66hpa2S5p27f6a1spuIpp29foyisH960469gqq1r4KbhZfAjrvJuJvrtbe6nMPAuImiwsy4mZq6rYrUrMGel8HDqaeLwbmdsKecy530yLqQ0a+owIbLo8aQmre2mYrYqryfw762oJ+sl76UsKnHmeqcvbSfxcnPjKO4n8uRlLu7mtXmwJDK46rGsN27y6ad3sPGpNvKuszXt6Dhmc/LtoqJvLrBp9Hiu83lntCWod3dw6/cusenqNXqx7Lgw9WX17nY2rGNoMql2NyyxL/isMe/78DHpry8xdGe49jKn8rQmOqg77m8laR8p8Wa29/EyO6rkOCZ3tnKu+Gwzbi03u/crM682ZqG2uzcsJ+WjmNaWV1qYz1BV1tZWlRjXzpBjGlcdXF0XT9AaWlbWW9oaVRnrZLlkbSXp6C6tpSumLp9s5uXq5nYicKHsraunIOdo79+lJC/ln2LjbyYqcPQfKibmbmjube7lbaVg6ylr7TIoa2dvaGtscuzlJaOupOitcnJhpGrvI7DrNPCmaigsqXk1LXIja+q0qmt3c2XqN+SsJ6ozNmqmb6tyJ2gpc+Z66edt6aRz72FlZ+Stpt1mbmJ3p+smKvUkd2H27q+uZ3IpsKd6tjGw8umnOCu46rbq6fAp6qbos65l9O2r6Kcu8KqpdW2s66Zuuaql9i1ua+0qNexqYKruJ+Tt562n5nHsp23q62Ls5PQr4y2tbeSmqOsrZWxureZnYzMUUJBP0gyOjo1UUk+SUQ9PjQ2SE0/S04+Qj5MWElHTkg1NTBVV0pMRUI6P0BjXVNOTEZEQjpdVk9OSkVGQT5XVlRMSEZHSEVqiXFmiIt+Tjpsj253fqiUYkN+iXqOjIaAUmBobW9+fZd4YaucmdCWzqm/ucKVho6gzK29xK6e3KqTzbHWpbO4yZG/r7CgxMCKn7O1lIClusiOtMa+hI+PtL+hraa+qrOxnq6aoMrBtK+mzrChl7Cymqa2w5mhqMu8j7OkxoWqjLa2jqervXm1u6K7j3uss5TXpLucqdGqr5anqrqXm9Wg05zrg7yRyKyszZLppsiiuKukvZbalL+d1rrBqo+4wbmOz5fTtpKDrMe+pK7lp5Kgt+K2p6vImtXn0MvM5Z3Grt/Dzaai5MPErt7RxZvJ3J/pnMzIu4yNecLCs9fkwsPisaDQp9nWx6/Vrsq2pNDs0a7hxdWeiNjZ2Kausb+c26TQsr7gpMij6sKmxKHSvMuh3ti0pLHand2Sz7e7l7N7z7qc2I+/oLSKv8uKyLTGrZapjcin66u4ram4qtGSvqzJs6Gp1bGy6uLMuuiXz8vhor/EpufWvargzLWlw9mp4KXstMybvZOvzbXr5NO7qtuky6nn16634rXPy63jt8iM6L+4yJr03NmSpKXBr7Ds1s2yzqHFqrbhs8+zxMu+ruuez62m1Kfcpta5qNfMmcPEr/DZ0qmd1ZjEoObWuayz3c7XrfXFxZfknZfSmNDa1aSbqKzLjuyIvIbEqMeifqGXw5K/ra61jd2HuZPWtMCPenuZe22OcL+F15GVxYPGuLiIrKW/mYvAmrGKdJakiXqgnsGFbI6unGpEc1pCRktRTUBCOFA1Rjg0OlFGVVpTQ1pIUU9dTk1JRj1COz83U0U4OUtEQTY6PjY7ODYzOT83OzMlPDQwLyYoNCMlISUjICMhtJuemX9xZTwrEwUCAQAAAAAA"
  },
  "slipstream": {
    "seconds": 213.3333,
    "wave": "a2FcQ1pSSk9bYldPVkI5WU5iVlE6S1hfT0dIVlNPO09MTztAY316Y2hzVGprY2ZvW1VWW2VocHpSU1prUWRhaGRuWmFrXFRnsIJ0i7iFfHlfsYl4g6qnY1lVr3VtjbCGknx3q3x4hry/ZX+EuXl0kLeCgXhjq4iDfKqsYlldtJt7eJx/hH9snUs6S5ChTmyJyqK6uJnIyJagw6XDo3XYzMepxI/mmqTMu7GYvobjo4zPyKq4vZ/AxaHDzJydxqu9g3fbvsmlyqXYoqzL5q++uqromovZv77DvZ6+tZ7ByKKcwrC+o3zZxsqmvZDnlKvPx7Ocu4XdqZHJyLG3v6PCwJ7CzJaexrDCgojdu7+mx5zLn63M5bTGu6vrno7YurbOwpa5t5jC2JKWwpG9nW/LwKuYzILdnqe9trGYzX/1sWXSubq7vI26t5XA15CZwqPAhH7NyquType+iaXE1qSyuJLho4TLwaWrw6TBqqWqsrGrs6TDu5O9v6yHyaCunqipv6eosY20tJ3RtZ+Wsq3Wr7GqwLOvtJOwtpKf19W1tqm3maGvy6Koq463xYrCtsnQp6O7p6assLGus6fEu5a8vq+HyKCxnqmpv6qrsIuxvp/Ss52asa/TrbOoxK+xtJeyt5Sf09O2uKW3lqOuy6KpsnGdsIfAuMfRnn6AiZiekoJWlZyNiZmYl49XtaaOicaRmIxpraqNiLWae4dRsJeAicqKpoxzroqDjr2agH1lrriIk72VmY5ssZ2Fi7ymjoxqqIuBkbydmotgrZCNk7PGnpVqwrGincelppuWk2NpY4Cve4CY1JXCt5a1za2ptYewuJWm29aauKKnjY6/s7SctZW1toi7t8e+roStx4610aSkuYa0u4+k2dWdwZStp5+3y7WXtoO1rJPAsK6XqbLUqK+sv6+ts5izu5mk2NW0tZ6+k6m2v720tpi3woq+scbNt5utvKS23LWpt6y1u5Gg1sWrwaaypKS4tbymsI2wwaLOrK+ltazhrb2rvruvt5a+t5St1dW2xJ3Bk6rWtr+0tJqzxI3iucnOt5+5vKWy0bOnt7C2uJqw08WsxKrFoabhrrqntoy9vaTeqqyjrpbHtp+x16+uuIXCuI2p1tOZwqOxj6HXqbmgt5fAuIfYuMa8vImzx5O00aaeu423tYur1MeLwZi3najewbiUrFaRrpLapbGOppqNkKCfk4ZRnZOjfJCbjXdIpZKEjI+SkoVVmJKGj5maipBbmpyDgJmTl4NUmZeSiJGUjZRXlnx4f4OGk45WkouDgn+CgIVTqJKImryhnYxsq6mSjb+hjIBkt5mPiceZjohkr6GNjbeljY54vaOHiLaho4dnsamQhb+kiYxpt5OLrK+kzrWFvW1can7CfICHloKAj4h6iXx7g4B+fXJxWlRPk4l6fIeEgIJniYB2hISKUGJXo4yPg46Lk31pe3aBgoF7WExaiqKZm4WKiYp7loSBiouJZF2CroB1ibCJlnxtqXh0h8DIZ1JUs5t/h6qBgnlotIp2famnZYZ+upu4gIB+25hquHqohnjcoGdnsYyufHd5oJBpokWWRj2imnOIy7q8lYTEyKaiu6TVrrDUxqWuwozrioPQvZudvJi6v5/KwLKyxrm9m5zHzbSrvqjassvSwqenyJ7hgpLM6aubuqe7w5vYxr7Xx7TBjJO91qitup7IlL/aw6asvpXlipfSxaScvpPKxK/KzrS6xrvDmpfF2LG3up3VotHax6qpyKPph5bK47Cdtpa2xKjTucTUybXEjnvB16afvZPIoafHw56cxYvrinzAwqGnypDMvYLPsbPGvJS2iZSZtZ+AvJ/AoY69lnFoupqzloOD06Vzq2+GaV2hkIejtICHhnxyQ01PSklDQTlCOjw5PkAgDAYDAQEAAAAAAAAAAAAA"
  },
  "tidal-glass": {
    "seconds": 232.2581,
    "wave": "ihA6iUAYg0EmgjAajBc9iUIegy0VhDMclXFXoG4yglobhVgtl2JSjm89gmQchFkxjJWCq25WkqJhlZlpipCIoaRogKdalqZmlpR6knhZgademaZioJhujqV2eKhfjaJljKSApKV2k653paB9nMiIsqWHis2CpZuElLh2uJBpkrh6pLd7nrONqbORnNWCr7+Vo7aLsZN6nMOTq6uBi9OTqK2Sl8yEmrSZmcp9tqJ5qNGCru58m8Obo+urgPCpk9Wfn62MpKx9ka10p7ODoc2RsKqhhMuGsbWIlbV8tLqKiLd8pbF8n7qUrLG1jdGGrriQmq+QnbCGkruPpLt8kduVpq2disGGqsCckbuJnLycmql9o6t3mLONqLKoldCArq2glbaRo6t/m7aXtLGZosqQtK2efs6IrquIlcWGuriNkcOUq7+Cm7yXtqmvmdiNrcKbm7uTnraFmMOgtL2Nj9CWqLagibyJqb2fleGKtOOXpcuMuNx/nr2cpN7AkeKzmtyekaZ3lIaDkY5wspV6lKGFlpWZiZiHp4aWjZ2Lk6mRoqh+mbyLjo+4m6OhrKKupbabnKGdk4uFspiKtq6Gm8mRn5zLhaaTpJ2im5eSj6yHoa+HrcybjqypjqeimcmVp8yenKaKlYmBno+FsZ2Flb6Hn6OaipGLp5elkpqWlraNqKqGmceMlJK2mKmon8Gwo8mRksCWgaJ8gbWelMKOl8mflKqQZqOGfbKLkKqAkKaKdKSJk7mEe7a7kqancaSYmqyhmLKPd6J6gLCYhbCKgbiXfa+kdKSDhaaUiaSVfqiRc6eNq7+WipengKKYd7qMh7efmbKwhJ+Tg7GYkLuVppyIjZmui4aec3tjo45/fqChlY6Xanpok46ZhYKhhpWOcnV0upOYi4eCsp2ZhGtuk5iOnYyXkXuHd3tbs4mCg6OGiqCJbZCOpIyof4CpjIeSjoZzs5KEpYGMmoyJimVkuph/oJaUpot+pmh1tY+AqJh+sISPf4lk3bZ9o699raN6gaxolJ9/k4ebjZd8sJWFj6OLm4+xhpaYv5awkZiLuKOHrrGFsbmJob+ksaOVrKqkra6QmaWRk46Fl5WPtKCWlcGGpJqcgpWUppakoJGOnLSIrqaJpcuVkq+okqOfm6usqM2Vn6mnjYeakJeVtaGNk7iNl5W2iZWXwqeTnJ+OuLSKorOFr8aRpcO3qp60la+krr+dlqKWlImDl5aPt6CZksKJo5+bhJuRqZiko5OPnrWNqKWEpMuJk7Cuk6SZmaq3qM2SkauTaqOSiLKKp7SOjq+Tbq20hJ2MnpamprSofLWXla+bmt2ZpbaqeK2glrG3jsKMlm5jXm5gUVdZV1AtcmhrWlVRb2xiZ1o2hGVWWHViYH1gXFRAcoRqTlZPVHBxYF1Jp4p3ck1TVpWQioM/n456dFFmWp2BkYs/jI6CdFtSbpx/hpE+kot+e1peUpWJlolBm357fmBbW6OHiYROk49+d15jXat5l4hDn4V/gWZTdaiIkINPqKCGm2FcaLGQk4xLpsCVsqV9rsGXu7GCmdSWrauKrMqKvrOXmc+PuL2Fpr2HzeCHtLmcoeOpgPWskdqhmauSp62bk66SqrKTpM6VtKmjgLyRsa6fmLuSr7eKjcOep8KYncSZsKutl8yVrsGTmKOTmaihoMSit7yRkr+gqbKhhMCVprqgi7mRosKcl7WcmMCdkcmnor6nlOGOt7SZlraWpLSok7aXs7SWos+XtK+jgseRrqmplMShubyWj8OUpcGcrrmcvqGtocePurWdmq6FuKCSlcCTramCh9OWp6iNd9WNdLaihXFjZXJxWHtpYnA/eX1cWE5ZVWh1Z2FMt5KEhY2Ph29aVF1RU088Nj8zIA0FAwIBAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
  },
  "night-bus": {
    "seconds": 217.1429,
    "wave": "bV9PVFRaVWdnZmhdUk0gYWhSSW12U1BvX2NjZHxramdiTGFtS4apjYGKn42Hnmh5oZSFeHdnXlWcpZGHjZWTlpBrdKCUiY+Re2pVzrWNoZe9g42WsKR+z4aHt2idisWLhKatv4KloGWDsad85bufwpnGioyCm7CIjYaAkqLbfbWNWp2Bz5iNjouqhqeKe5yIqnfZrKGMgeqblJGTxGCrjc6Oc8uBuHp3morRjJagk6mBsIFWl66HvcOIp7l9x52ZuKWtbqGTi4iux4XHjY2mjdWUrJePyIanaY6mmq+R6JCYkKTOkKmanLw8mI+pl2bLiJdQhIxnzH+TmJq0g5+HgGekrqK7f9+eksmCjXu2rXyfiYl4s9mNs26OkYnQoZR4k6GTrm2ZnYCjdcajjHZu54KXirfNRJvJemhn0IetaJWGiNCBl5ivonKzcI98uHqtwYy1a4XJm52frZh0pYd7sMSPot9/qIZ/xautg5d5oKZlk5ivoa7Ol45wuq6VtpSZa5KTjFR3x56DvpuNdLK2kpaahnJ+vYp8jZB8vrqNlqG2mIin0o54tpGSX4e/sZS2bpmkxbOiwJmQeHOKiYC9pGq6uavgg7qIkJOurHmpi8xmjseqtbKHo6LBkI6QjICDxJSUdZ2iq9GdpJq9uXqnl52dq6B5Yl959YmplZCbdbKIoKbBi3GKmZCEnoq6rZ2kv5+soopycXt/ioeRjGuTjHyEhmYtp5B3fICNk4aWl4Vrn6SWkYZ2IbWWiXF8f358hYhxY4J/f36LcC26jnd3g4mMfoyXZmiSdWx7e0squ5CGiY+6qqWqfF+JvoSxl6eVd8yWlpSjfoKsp5JvpYO5tY+dnqK7kZGppYinxJB3Qnqxoq+JoICWxZecmoCMg4aKiXqrmaKorcuOcr2QlpqnjqyssHNSyrGuooKNeoLKl5LPiWFfppd4W4F3zZpukYGswZGQoY5znK1+W1nFl4ijgYlktdyIj56MTVuig2+bfHOX0YHGj72+pY26qFyOn6dfdsK0u7R7jIG5oZWVh4JApLR8YG+lf6WUhZ+ot2+TjcyCWoyqglZbs5CXnWZ8dMatlJKejF10t4JSp3yCsbaSxrK7fKmOhqaLnISXWILGlq6YkaFxyIiMkZiLfJ6Ok3mJjaG8lnulqrlqkJmrn7GqkI5ch6+pm5BumpTIip6Ji4t/l3uSkauciMyUmrRSv4GOl5i9nKuym1yFu6O+kW6wn7yGtJmbgYPBhph6npjdt6Nok6K0m6aIlIy6mIpgRnXDgr2Qi5tmvoi6jp2KfJuXp4W1l7zCmdezl6eMjYWFjZSIkI5xcIpxfH6NZhqhm4aHkJCFjoyOdXmegYJ9jFEbpIyBinqEiJadkkteon6IkopJH5mPhJCAkZGekIh2eJ2gg2+EMRSmpZB9g4aEimtvX457hoOBg1I+uIl4hamYjZRmcHWNhYSNdnRniLmKlI+cioyccI17kp+iiYWKbI2doZWLjY6YjmyJrKN/dJeSiGzpt5qSk7J0fX6dkXfSkYa6UopxyqKFsKq5jayWUYafsoS2w6LChseQnb+huoKenH2Arsx2trxon4vcm5umiqt/qJdTn5ithtStmJOEzZuXp6PJYJOJxp6T1JClh22hkcyIgayqun2geV57qbOhu5CXxpjKg4t+nrSJr5B3hKjYk6mJT5OH0KWOiZCrhqeChqJ/qXbDoMqbj+mYnY6LyGSazq2Md9OMynpql4DXi52blqN7q2afj6+Gw8WPtqx8xZ62n6G0caCJioGsyrbFg32hitOGqpSPuoCnbZOdl66K5I+XdaCqmYmLmZaQmXN8X3+Ajb1sfmQ/lZ6Zn4WQmqCAcHuxh3xnc4pvXbOagIidoqylo6GlmYVtc3l3bFtlXmNgLwsKCwMDAwIBAQEAAAAA"
  },
  "borrowed-light": {
    "seconds": 210.9091,
    "wave": "UHZ3VGJmUnBvZj8xLz50kGk7ZWJLdHR0YnuFeFBmZ1l+d1c3JURkdHBdS3xrVXpwcZ2rrp6FkMGkrXyAR1altaCyhLOrmIONcYKknrWcapTFlLR4XEOhfp2imYqqqppymIOmyq2ksb6rrIqrsEuRuofFyYlRqo6eprmcu8DBwpuivp6w2600lKCStb92lKbYpaCmcc7GvLqvwcF+tY+hrJCllbC7j7yxl6WwpZnGlMK9karBhNGRo5SBmqa6laOwmcC1yIXj3Jy0spm/t5y4qZu1j7zG2K6MxZilr6uTucmqvLF+rs6R1cSRnqOorLeTq7Ozr6TIkrXVvMvDw7mgtLajXsmpo+DnoYvKqcadrKezu9DFrbS4kL3ktqGvoqy3pIuxsN7GzrWc17fNsrnAvobXm6nAn7+J6rWRyLmNq6KNlMOcwryNsMWV3qXAo6mlrKyXq7GrxqbDl77Tq7jHo8GvvrmnlMSYp+HAtqfIrarCrKmovrXUsIe4zpjatIajoLi3soi8uLDBl+Cd9du2t6rAp5qJyaNIk7OLwq2DWq2Mm6Ofn7nGub6dnsuC0LSrk5CejbqpeaCj36q3o4jQkbC6s8G2h8aVo7WJpbGxuY65saKxsqmdzaG5xI6tu4HelKuWhpixtZ2ooZ+6pcCFy7SUhpSIlZWKkU1JXld4kpeAgZaUg2NqZ0p0lJqIjoyNko9NYlyKoJJ/j52EmItTaFpRmKiRnJiQioiVXWBwhoKNjXienId+d3dsT4inmH+IloqXZHNxY6KZp3qgm4uXjX51Y3KRpaR4qJGXtXt0QDx4g52rjYewnH+PeZCTprGjjpGbn6Rqdk46jY6ao4aCm5d0kHOA4KLCroepvY+6u3i8qJepp51wrpu6m7eCwsGovrF6x6m5zbRvmMykp76Wp7SuxJ2zesO5rqqoobmbl8mYNrumkKjShVOrlbu7omnGtr2ZosSjg7ijroylnZGmxnaUspy3yp1qyqfCra+3t5TyqJ3ClZu2zKGCpLWvs8CYgrml1rSKybazvJGto8CszLOxrsCqw7S1mNO2qJq8jL2yn8apcNagj9rHpHe8wbyaxYqpwLvDp4K6mp+6tXKl2q6lvp+9w6q6k9SS2MbZv6qtxZWp35tIuqGhua98W62Xvqyzdbm6ssGnxb6StpS6oOGSkcmkl5qsocHCjYLPoKqfg6yMi6dxb0Q/iICisoitr599cmtwm7+loYWVpqeKXU5BO5mNnaWDlZZ/cnF1fq2UuaGHpKe5pXdZTqaPpL69p6Wmpnikl5K8o7m3i6mTsZiTU1Oclqq8k4ymopNxl5aanqqxo6W5i7KVekNXoIWpsZKIvLWmjJyLlJ+vp6SInqO1fYlPUKCIvbWAm6Wlm5yFhdGyzsietcKe0sON1Jas2cianr66ssPDn4TEvbvAlsG1u7WEqqXQnLm+vMO4tLaPvpTMybatv5e5tJbEo2/EspHntsN21ZXDnLyC4cG7v6rHwpettb95oLOtzreLtrK+vpe9l8e8trnVpuecq8GZy8qlmsTLo4LJnMGto3S3ns27uMa3jL+7tqedsb7BpoevuaXEyr6i25e8xLW5z6K6nJHVmr7R3augzcO6p8WbpNLEybCOzLCu1cihpMqxqr+bsKK4w4uvlNS8vLy8mbOuqMCjaeK2mtzBtYW7rsWvvXy9t8G+sc20qra6sGygsaWzr4utrLS3mb+h07qnobGzpI/GrJeutreE1aSJVq6XxbmqeNGbq7Cjx6mGp6WnjNWqlbKrrZ2wmcSwlG7appmVe3+ZiZd7bUAqcZujnX2Pk5dxY15soZianmyPmJqGYj8xNn2To5l/oKGQdXhwc5uVkImCjIeMjmI8PDw9NTY4ODcmEAsFAwIBAQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
  },
  "magnetic-north": {
    "seconds": 229.5652,
    "wave": "o0KiW0ecRDyhSaCDR6JZS55FNqFLoXBBpE9AnkAsokmga0SiSD6dQqF8Sthsjbmhd6xox45ItW6HvaVirWTGeUrUY5HCq72MXNVfPudikb+ju3Nd01ZD32SNtayskWfIVkDcYrmJpayYaM1VPrdlunWlrY1bxks7y2S8XKWvkFnJR8ujpbVorcSSmOKp0H+ftreuwaCZ3qXIaqW8uo3Hm+WppsyEv7+6h8mM8YLIvYWuxsShz4ffeafTiarFsMKUktduwsmXp8Crxn6YyZ6uyoLWu6PLpLzb487JocWLvtJ+qOWhtcaJxn20w5md4aXRy5q1arC+mJncn8+Ln8GJrL6Sv9Wy34i0v6e80aOj0qzHhMnFtX7HhOSl8udzuMTJlMSa6H+yzpHit8B2wobec9vIvae5yciYm9x1ws6buqnBvZ6T5bmywJm0v7O8k7fpw7/JhsKPscWpuvDCytadxXnOvpu33be+0a/Jk83UsbHcusyatLVwqr63qNnFyYK9wKKmxKCY7tbfi6jJv6/PlN2fudCEy7K9idKg2YnaxoKpta2gsK7QecTElcbBq8SamN14xbWZx8i1z4Sk5afAwKTCsb7PnbverMnKobeOt72Ht9i1w8SSy4SzlMu12dTad2pKT2tqUUtmVEhkYWFPT05kalZEV2uRj0pQUXiAWV1OYnNxTVFPZHZbZGpvUUtebVpQVGVAuWy8dMWDuXGtiUG0hMSUvmy5m8Vnlr1yxHDQbq9/yoh252622MDznoTkcFXlbNaXw/WfduJzVOaF3HK/04x+5GhOrmO2dbpwzHfFab+nq8mDxsqKpd7A0orLsLux05iu2qvUeca4q6i/r8entMmQ0b+ldciR3IzqzoyjtryYypjoc7vPlKyvxL6emuVrvc2QsLy2t4qi6J/AzI68xbbCl7DqysjFk72PuNKGn8qouMJ7yIu7xJma5bTkv5rGab3EnJrhqtCRntaLr8OPr+TNzYGtwKXAyqeJyrDOfanCqIPKgNGfrMtisLSvhsaf5ZClyXvKvbJ+xJDmctPPj8/BvcaYns56sdSEusS5xaaj5ZjbzZLEyKvLjablpbfPk9yPqMiXwe3K19ejt33Azo2Y57Oqz4uzg7zGn5rmu8mVssR2rcWin+Cy1oDVxLmzxJ286brfire8yKTHq+Wrr9GGxMOyhcB+4ZLVwYvPu8h/xJvjh9LHjMW6v8KimON53cebxMK70JKe15atyH6uwLnEo5jUqs3MrLiTtsOCodmspdaQxIWlobK+vsH1el1cb2hmX1dXSz90a2FcYVxtcGFChYhlWVppaG5yX1J7dldfYk51X2BiS4R2Vk9xV2hjWkpIYmV1YFplY2tdWULAb6Nhl4egc5x0Wbdsl2OafaJml2BC04+e29PQlZPdinvChMuOv+SOk+B5Y8iH0Hm3x56T135sxXWgd7+Pyou7mMG6pMR/ssiUms+31XvEtKa205ur3qzKeLy6pp6xq+WossqQzceofMOP847btJq1w7myzpjagsy3ocmyxs6Yrddu1sKku7auvo24ypDBx4XSu6zGk7Ld1dPQsreSw8iQnea6uNKeqZ/AwKSU6MDIy5K3cbK+rqLju8qltsOOucKms/DFxY23yanC2Zmt2L3Ff7uxwKLTpN+gq9B2rLavncKx2oXFz4vDwK9zxontds7KlLfEwMqUpuZ9tc6Jqr6mxo+e5ZTOy6G1s67IeZjcnKe8kNCQpYKcu7y738FitnaxrZhdyVA+3ma8YLSum1zMS+mtc7Zeo62TX8lI5ISMvKOQrYxSzE6hbD6xRj+xRKmDPqJdP7BEPrJFqXhDo1c9pT0zm0mnZEOeTT6mQkY3S0MhR35zZWRcWWFhNjM1MSstLy4oGwcFAgEAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
  },
  "relay-theory": {
    "seconds": 217.0435,
    "wave": "QDk7QTtLRzQ8Q0U5PS9JUEA1SkFBSEZCPkc3Qk5JRVA+T0BGOThHRUA3SlJEQVdLP0Y+Q01XQ6tyr6CepYCDc6OupppzrZ6TspqOnoPpjJyGe2atp5eRnIltqsJtdqGNgpKke6SLw4+T13imjcSnjqV8fMShdVmTrpt9jLd9jo68k5GddbVynJFvqoCbf4N+m6R6rqyKh2qFla6thrmahZGqr5SRlqqhjIKdv3iIl5OndI51qpWPoWGfs2ywgaCmhKyTrH2FoIqmkOV4hJCUhKSdkp+ylX51vHu5rcChgoB/gLCVeFqSqYWEbbZ9j62EnJmJVriZoX1qq5GOdoOZgaWvnp19f1+IoJakb7KOeLqJqY2woqGkfnyezYhkmbupa5Sql5GClGqtkGrCk6Cmea2Konx9n4qleuJ9kI+PipKmlayqkoZ6yqebmcuzl5Z5j6h3dVepnXuGYL59mJt2nJaQsZejnoJarIx9gYWao5SwmZ90gpaakbOWZbOQla+AqJurqZKjdX25hohZj6GnkZSto5OZkpyjjmvEnqSXdKyQrn2ioZGleeOBhY6EmqSronDOkozJkqCTj72ukYl3j6NneJmzlH2Lua2UmptZnJ2Rr22imoKskYd7dYqUqYKxi6B+gIyikaegrpWSebWHsKmjjoh8e4OAep5xfX2Bkn6TlIR2eo16n3eEgXdyaZ2Og4aCcH6ajIJodoFXnpKAanB+gKeAen56kKGOc2xycoKal394bHeFqI6Ddm2DfKl9gHp0f3mig3uEfnh7kHV9cYN9eZx+h3lte2qic22Id394soGbeaCXinu3opaadG6wmqmPc5mbxbmXlqCIWqSqcYKgxXOC8IiHmKivhbScoW3Cjm6rmpubka6KgVxzhottWaWPpIR4tHqKloWilq5nrKeQhXSBnoJ9gLx9fW+ssIp2m6yTqp57pnh/qJ2phaJ8vJp5kauTqHO3i6yPb6WxmqqeW5mvir+DmZ2Bi5ywXXmwnoCM8YOBnbymjKqbp7yZg3CqlLGhh7eAhYeGm4dwV6Ozn3tmvH6Htoemi7OxpKCMh1mLoXuJkMNzea6PmHx5gsiQppxotIOXqJavmZeKo42DgXmOc3uCjId5ZoiOkYZ5gHqHgoNyb35uiI55hn53doSIhG15emN2iY6FeYp5d3lvfouFbqyPi6qCh4V8sYionIhftJWkjn6IbqqRd7J8jZKnln66i7iAi694p36RpZSQoqiwl5N+f5KZk5G/i6GAu429hHbefbaVcKyUmqqdj4K9f9OfhIOFipays5HBfYT1toiXhKaprqabj9B3jo6QqY6ZfLSQc42MloBsqJukkH+1j5e+k0ett5e2fqWci5KThVt+p5yAbbGWqYacuYGQtZKsmIyAmJuTmYCujaB7m47GgVHGq5l4e61/p5l8oYe+q7WXm5FchpF7gaK0YYzll46IebKpp5SgbMaXebecnpaZrJOWf4aYmnZWp6KsmZe+e4uYnZm6uX20e5aWfJSlj4aXtZeLhKWttI+cvIXEpH+pmZZvk5+apYukpoqIp4eGg8SDpZWPf6iRpo5kn6ilwZGrlomCqo9riZS3l3zrgpaQl7uapqqjr6WThK2UtaCVsYaPXoaRoXdXp5GUhG61e5GxgZV/smfDmpyEa4CaeZCAqot5r56uh4Sat5ukm3G8lIKOsaKhqayrtH+Ar5KjYcaInKmGrpefqJFeobxyvImenoOIlZNYhLWZj37nfH2PpLR+qKSbs4+HZ6ehlpWklYV5emqGfpJugHx0a3Cab4J9dHVjpHdpaoWJXZmTf3JyenSjiIJ8cXKYjYSEd3Z/pp1xbnJxhIqHg39qe3x2cG5zSkI+REdHSkNNOysUCgcDAgEBAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
  },
  "arcade-romance": {
    "seconds": 219.661,
    "wave": "ik1IjDFNkllBLpNSOoo2Po1WTDSKSD2LPTy7e25suXtrrlxukF97Y7JybIlmcaZqjGupinyyX3K0aXhbt3proGp+r3F0bpt4aJ9bkKuEf2K2danHXqu/ZauYk3xuta6xnG+zm7CNnNR3v698dGu/emiwXIOhcX1ns312nXF0rGaNabx3Z6pcdrVueVSvhHaldXazeopxnHh2tGOSxXyLfrF6bapCebN4jWmjgG2uW3WYdnNmoZpwtGN5t2R7r6yzoq9js6J5cW+ys7Kckq2qbp2Xu8iltV12tm9/VLCGgZt4cbJzg2uXdHGjVJG/enpgqnR2ukN7sHKHZpl0cLN6jZSOdX+WppDHf5O3dHttsn1rtFqLqXh5YrB0c557epNqmGeyd2W1ZbKvh6qYs7afp3h5tJmlfaOeqphlj7WdxZesjKzbeLO0gKyipYBytKKirnaCsp+kir57i7CLjqbXs6Oqa7GsjYZ5uKymq3mqvnOiqNndq65slsONuZHAuaOsiYS3o5ugsIWfoXyfyICPbbGRn5xwsM1utpenh4W4l6G6ga6jppmdtoy8v3WVzMC+nblrs6p6ini1n6SphJ2njKSFuoRrr3zWvIi5n7iznq6Al7eUpYusp6aNb5vZjeCmrpPctWiywYS0n7OUfa+Xl7p7iLmilYfCd4u9e47IrqOgxHazoIWJhbisn7eMoJ96n566vLKba3SBZGBkbHZHj2JgmnltboZpam1bbH5lYUiab1+WYG1rZHg2iGdgl3t4k31Ve3J+Y4Zvbph8aGKQZG1tYG2Scm9Ik2ZkfWdqc19lMYNrXJBuh8KNlKRzhIyRY2aalpl3iXSchG53vp+vncR1cbVAh7B7hW+deWuyWneVdXBrmpB7vXF1s3iDcMB2arRkiKh9enC0j3+jgHmqdpVyxZmJvmiZrqLGnceqn7KPgbmmnKK3g7OieLa1fZFxvZGprG60vHCxm6KMgrenp7ONrKSqoaDLhb6ldZOzyrWjr2iuqJCGa7mdpq14hrWIrITMk3Ovc6HtqqyurbigrYGYtrarjauasqZnmt6ZxaurkbK/Y7y5iqmtsYiAtZ+buXSHtqGagr9/ibJ8kbq5spbZdbm2c5F1uJiYu4Koq2qwm8G/oLZrt8mTs6KtrKmqg4u3qpqern2jp3Klu3mTbrOIvtp3sLN/s6CshYC4qKKwlKaynKe3yIDdpntyZ5BkcWxib5dycUmTamB/ZWp2YGUzhWxckG91wJCXonN/jotjaJqXo3iIc6iHcHiti7Gas3VggGFlb2p8PIhjVJtob3xoX3Bzbk9/Y2STd3JjlmVmfWp2f21lT5Z4eJx3Xn1nfUyHbWSraZLDmbqVubKjtp6CsaqZraaJrtZ1ncB3imuuj8TaYrXCe7GaoJGAuLWxrZenoKSoq9h4t7N4jLH1t6Wtcqith4BxuJ2krn6LuIulh8GVba92teqnsbipr56lgJi2sKmQrZ+ul2ec06HLr6qOyrtZz7mMr56xjoO0n5mtfoKepqWGvH6Bun+KsL+3msdxrqVyine7p5q3lLK3aquYxMSqtWvIrJmxsLazqaePhbaUkpemk7C7a6e5hZFosZu1pHaiwIevpqGDi7uduLmOoamen5fQh8GyfpLDwNKmvWSzrqONe6+XqqmBwKmbpIGyg2y3irm9o6eev621ooiNuLKrcraprp14oLiPuKqshrvPdrq0ga2oqZd4uZufsHSHx6erjMyEk7CLi6jcq6y7ZrSngoeLuMynp3yfpGWeluXHraR1ZmJxSl9kWzZyZWd2b2dsZWdublgwaGtmU3VlXmFkY2tnSTNyZFWEgGyAemZ7e2FIjHhhwMiepo+EjKKmln19dXZ9cX5zYYFnFhAGBAMBAQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
  },
  "sunward": {
    "seconds": 236.6197,
    "wave": "PTovJiwoIiwoLTUuJyUmLiQkIysnMy8mIyspKCQoLj0yJyYgJyomKSqbh5NbkZaGk22RlZJ6n4ahlY6giaBSl62LrG2UrYx3rYW5jXW3hbpWj7WZm3OMkZOBmJuTmHfEh7hXkL2KvHCRmoh7lZWWhY2al8NYhreV1m2kt5qOpZqNjX2poZdYlKaQpW6TrZaAqaO7lYepmLxkkK2SyXmWu4+FxJm9oIGii5Bekqygk3aUypCEvJrHlIfAk6hijJiNpH+OmoiFnI+mkInAmKllnqaVj3earp2GlJ+hhpenoqxomqimvoemspGWupOtqJ3Iqq9rqsScvnafppOTjp2xm4+SqsdnprKownuXwqKWtJCjk5iokZtjrbynsnemzp2ozaW1w5qil61zvo6gnH+ktZqRvqyhrpPGqa55m7iVo4KfxJ2Vxra/mKq3srplqp6dsoGtkqOa1aLHnZHCocGMnaWyoY2drJ6MpJilk5u/mLqErJ6ps4i7oZqZscOPmKCcpLKIor2voXuuw6eZsJ25mYumoMNqncizvYuruLOTuq+gn5K1oZVupNSnxISkxZ+gw52km6yfmql7n5ue03yjj2xkcJiCXFE6MTg0MjExLUxBMTI2NDcwNzNhTkM7RDY6QDw6SldBOjk9OTxAOUJHRjk2OjI2NTcrUUg5PDk1Ozg1MU5HNzMuLTMyMTY1SD84OTQ4Nzs0S15RQlpZST5MXERuTT9ITExUQkFRfHBQaUlpSVBVVWBxVUdNT0VGWVBIfVVMS1xRQGxOQ3VgREhLVEZOX1tjZ0tFU2VWTlxISWZSR1JRUklYWGNyXVRJam1FW2lXcGhHU0htWU5PW4ODYG5Sb2JXZV9UfF9aTFFWSm1jTm5cUFNkb0hSkU6Ib0hbTGdOWXNiaXhVY1NWjVx6Wkh8Y3hQWHBba3VlzpmFw5rNmqTSnstsmMCgu3eXuLKAqKXHpJS/pMFyrLau8oir37mI7KnlkqfNptdnqdqk1Hqg6rCY2qbprpnSrsp+p8aiwYWss6yZ9bGagnqdgrCBqbjNqIKhs8SflKSbppu5oMN/t563xpGoq5+Nup+roqzFo8OGur6ut4a2vLmjp5+xr6qYs9t6rMepu4ekvqCXpLiih6Onn6iKp6mgvYCfuLmioK22xZ2im66AxJSmnYWiuqiPxLOetZTDsbF/oLqcqIenyZ2Yw72/mbK5s7pyt5+fsJWrlqyY2q3Eq6jAqb2RnqWtoJOdqqaWn5rWpqTHoL10uce5qo6zsqyVvb+UkrWtoqWat6u9oIqlq6mamqmtupeVubtsrr+3t56zua+ZqMKyka29op1wqte9sYiju6uboKuhnK+ipKmOn52nzYCovJOKu7+7kLqss7SRscC3loa1rZyioL6ri8GipKl2pp2nqpGylru3rrm9lr27urh7tayxtpSvw6SbnbHawLyzpr2VpqKso5Kyn6OQrqaelKLKqpNidZSzrJu2rc6ooLi4wqeVvLCErrSqw5K7n7eiv8m+lZG5nKqCwbC9wY3Btrugurawt7uenK2DrZiwyIytr7GVwqezlLm8pqeBqaSpkJCon6ahsqvKs8Sfq61wyJuztojDl8Cvnai0n6LCuZ9/vMTGvoeaupqHp8KvgrW8trZ6t7e1qYm4mqCZr6mYq63Lrax/rMWZuomzvKuflqmii5qQpcZ1qLSm14e6wqOJpp6SiI2popFnlaiNpnSVrpF9paHAnZCskrtojq6Nx42Uuo6GxJy9oZqjjZFikquhkneUzY6AuYzHh4y/jqlih5eMqIyJmIWBmI1mRFJOW2o/NTAqMCoqLS0vOTMlKyMlKSQnKzIuKCYrKCcoKyArMy0mJScuJCosdKF7fH2IhYJyU1I4QEI5OzIYCAUDAQEAAAAAAAAAAAAAAAAAAAAAAAAA"
  },
  "salt-lanterns": {
    "seconds": 223.3861,
    "wave": "V05BN1RhXlxDQkNISzpBRDhDPEY/RD5QTE1ISkxUVU9BRTw5XmJSSUI5PkI9XmpNPVBeWlFWUVBGT0tJS01WVVFOU0teVEBIS05QQ0ZJPzhHQVVLRT4/REw92ZeHjX+OoJefb4i2f1ljzI17fpV1Q9WQhaCOkI6RmWyXuapu3ZyFh4GEgEQ/8JeFiYuEh4tyy6qhdF5qn3uGoY9gS5yMhKaghomQs2t6pWQ3zpPDk590cE3fgX+mkISMi8Fhg6SAQnHAj3mBmIFQ6X6Am4aPj5KKWoOgcU/YgJSQj3ZdUeSMgoyOlpKRlFm4l4ZEhbuGfbuKa0VEa1dx4I6Dkbx7faxzpuF4ioR6cVNu2pOhnZOLjJGyjaWjhHFV2YudlJJR4q+cmrCWoZGjdJGwkoXZiZGVl4d9VOd4jaOTnqKJl3rHp4FaYqCKfKKYc1GykqqpzY2ipp6XjMNv5IKQt5OWgnHnhI+kpZGNlJp6mLGDZn7EjIeEhWRP4YyQlJSTl5Bqna6Zd9+Yj5mEg3ZM15mHlZKum5uThcCsgGeLtYSUsYtCV31phIb0jIqL4Ie+em3Meoqfd3pRfuGMlqiPoJmkpYGivYeDX8OMkYiLU+CclaGmlZqNi3Kmu4XjoIKRjYhwX9+MiZmam5+dkYXJoXdhd6yMfaWSVU+uk5uWoKGZmY2Mn5Zy4YSip5x1c0jfkIyZk4+Omb2Tp5R6dm7Ii5GSfEzemY2kmZGWo4OVw61uzqCWqoJ/c13hgYidjpqOkYuto514jHajjKqTglJwbWh7zYqNhsqCfK9t0YGEhYB+Y3emkYiHjoeQhoN8jH53P0CbgIWThzehhYWQiYuOinSBjYp8o5yEf35+R0akhIScmpSThoaTg4RyUpCvfZODe0+Xi5GLhoiKglOQjYF3loOHiYF9REejk5GRhYuOi1ekhoJCQZaJh4SDbUanh4WPk5CEeDyBcW9jqod+foNtR6WThYKCj5CEhnKDgWdHRqGIgoGESUljVVOwhYeYioOCf26lgX6CgodKTNOKiZWIe4ukioOjdExwtnqAg5pH4qCNspyPnJiOc5WoiuqHhIWDdWE/4ZeJkHyFiIxmuqKFZWysj4GbhlRRsIqioat5i6VviJRx2rCYn5eWalHohXyXmYyQlrGWso99csKciIubYmHkkbqoloubl2qfw3XjnpSYjolpUuGUipKoooSeg7GtknN0s4KZsZJVZYpwc7ytmY6xlo6PfNiPipmDfGOA1ZOumaCgk5+IrayIYnvVmJeVom/sl5ylqZiimH2ZtZeH34KLkpWCfFXtkJygkJ6anIvatH5Uga+HhqiNT6+fnbWvoJGurF+Vwnjne6SnoH52WvV+ipecmpqgqZipj399zpmNh5V7Teylt7KQlZaXgKqffl3igZyUi4VrS/KQloqal5mQi72ci1V/q4ePm513d4JooXTRh4/Xmo63fVXUeZKMhXVbcdaZnZqvlZmkppe+lXOfx66Pko96U9yduriflZSXhZizlXXrfoycmotiSeiGiKORmZGVlMGsnm18abOCuZqGT5qhob67mY6TpoyXo3peyqLGk5xudTbihKGinYeMmJqJl6WFaXPCkYWHnUjrnZSok46Ll492kaJ7XtyPlZqAgnxX4IWGlX2Zkpqcl62ug1pvr5eMmYR+U2KBYY9t1ZSOm75+opB15XmCfYF8VGVIqoeKiJmMhYSAi4dzbCgqj3Jvd3VlJJeSg4KJh4SCgEGCb2VejIRwcHV5cSorVlZAREdUWUxLRExBMS0yLCQrKiguMi5LV0NARkpLUVVFLCwmKyRQRjUzJiYsKqOgjISPio+ZiIeKhouHlI6DWlpOTjtUWFdOWzpNU1JeWUtFKQ8KCAYDAgICAQEBAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
  }
};

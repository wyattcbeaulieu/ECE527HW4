import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import hw4_games as g
th=(0,0,1,0,1); r=[g.R_HI if t else g.R_LO for t in th]
U=g.payoff_tensor(r,True); a=[0,0,1,1,0]  # P1 W? build optimum index
opt=g.game1(th)["opt"]; print("opt idx",opt)
for i in range(g.NP):
    row=[]
    for k in range(g.NK):
        b=list(opt); b[i]=k; row.append(round(float(U[tuple(b)][i]),1))
    print(f"P{i+1}",g.LINK[i],row)
d=json.load(open("hw4_results.json"))["sweep"]
p=[x["p"] for x in d]
fig,ax=plt.subplots(1,2,figsize=(10,3.6))
ax[0].fill_between(p,[x["bne_sw_min"] for x in d],[x["bne_sw_max"] for x in d],alpha=.3,color="#4C72B0",label="BNE range")
ax[0].plot(p,[x["team_opt"] for x in d],"o-",color="#DD8452",label="Team optimum, same information")
ax[0].plot(p,[x["full_opt"] for x in d],"s--",color="#55A868",label="Optimum, full information")
ax[0].set_xlabel("Predicted availability of link E, p"); ax[0].set_ylabel("Expected social welfare (reward units)")
ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
ax[1].fill_between(p,[x["E_load_min"] for x in d],[x["E_load_max"] for x in d],alpha=.3,color="#4C72B0")
ax[1].plot(p,[x["E_load_min"] for x in d],color="#4C72B0"); ax[1].plot(p,[x["E_load_max"] for x in d],color="#4C72B0")
ax[1].set_xlabel("Predicted availability of link E, p"); ax[1].set_ylabel("Expected player traffic on E in BNE (Mbps)")
ax[1].grid(alpha=.3)
plt.tight_layout(); plt.savefig("fig_bne_sweep.png",dpi=160)

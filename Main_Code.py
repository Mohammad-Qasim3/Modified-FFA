from HHO import HHO
from FFA_CHOBL import FFA_CHOBL
from FFA import FFA
import numpy
import random
import copy
import math
from numpy import sum, pi, exp, sqrt, cos
import matplotlib.pyplot as plt
import statistics

#Defining Transfer Functions

def TF1(x):
    x = numpy.array(x)
    return 1 / (1 + numpy.exp(-(2*x)))

def TF2(x):
    x = numpy.array(x)
    return list(1 / (1 + numpy.exp(-x)))

def TF3(x):
    x = numpy.array(x)
    return 1 / (1 + numpy.exp(-(x/2)))

def TF4(x):
    x = numpy.array(x)
    return 1 / (1 + numpy.exp(-(x/3)))

def TF5(x):
    VectorLength = len(x)
    y = [0]*VectorLength
    for i in range(VectorLength):
        y[i] = abs(math.erf(x[i]))
    return y
       
def TF6(x):
    x = numpy.array(x)
    return abs(numpy.tanh(x))

def TF7(x):
    x = numpy.array(x)
    return abs(x / numpy.sqrt(1+ x*x))

def TF8(x):
    x = numpy.array(x)
    return abs((2/math.pi)*numpy.arctan((math.pi/2)*x))

def TF9(x):
    x = numpy.array(x)
    return 1 / (1 + numpy.exp(-(2*x/5)))

def TF10(x):
    x = numpy.array(x)
    return list(1 / (1 + numpy.exp(-x/5)))
    

def TF11(x):
    x = numpy.array(x)
    return 1 / (1 + numpy.exp(-(x/10)))

def TF12(x):
    x = numpy.array(x)
    return 1 / (1 + numpy.exp(-(x/15)))

def TF13(x):
    x = numpy.array(x)
    return (2) * abs (pow(x,4))


#Defining Discretization Function
def Discretization(Y):
    Length = len(Y)
    BinString = [0]*Length
    for i in range(Length):
        if random.random() < Y[i]:
            BinString[i] = 0
        else:
            BinString[i] = 1
    return BinString

#Defining Binary to Decimal Function
def BintoDec(BinString, N):
    Z = []
    length = len(BinString)
    for i in range(0, length, N):
        tempList = BinString[i: i+N]
        tempStr =''
        for a in tempList:
            tempStr = tempStr + str(a)
        Z.append(int(tempStr, 2))
    return Z

def Fitness(A, ETC, TF):
    NormA = TF(A)
    BinString = Discretization(NormA)
    m = len(ETC[0])
    n = len(ETC)
    N = math.ceil(math.log(n, 2))
    DecString = BintoDec(BinString, N)
    #print(DecString)
    #Dictionary Data Type
    A = dict()
    for i in range(m):
        task = i
        VM = DecString[i]
        if VM in A.keys():
            A[VM].append(task)
        else:
            A[VM] = [task]
    #print(A)
    fitness = []
    for a in A:
        TaskList = A[a]
        AVT = 0
        for task in TaskList:
            AVT = AVT + ETC[a][task]
        fitness.append(AVT)
    #print('VM Avaialbiltiy Time', fitness)
    #print('Makespan', max(fitness))
    return max(fitness)

#-------Code to Column wise sum of nested list
def column_sum(lst,AveIndex ):
    return [sum(i)/AveIndex for i in zip(*lst)]

#Set number of VM
n=16
#Set number of task
m = 100
#Set dimensions
Dim = math.ceil(m*math.log(n, 2))

## Or bound is the same for all dimension like this

lb = [-100] * Dim
ub = [100] * Dim
## if you choose this way, the problem_size can be anything you want


## Setting parameters
objf = Fitness          # Objective function (Your minimum or maximum function)
verbose = True
Max_iter = 110
pop_size = 50
dim=30

##Setting Average Parameters
AvgIndex = 2

#Calling loop for fixed number of times.
BP1 = 0; BP2 = 0; BP3 = 0; BP4 = 0; BP5 = 0; BP6 = 0; BP7 = 0; BP8 = 0; 
BF1 = float('inf'); BF2 = float('inf'); BF3 = float('inf')
BF4 = float('inf'); BF5 = float('inf'); BF6 = float('inf')
BF7 = float('inf'); BF8 = float('inf'); BF9 = float('inf')
BF10 = float('inf'); BF11 = float('inf'); BF12 = float('inf'); BF13 = float('inf')
BFL1 = []; BFL2 = []; BFL3 = []; BFL4 = []; BFL5 = []; BFL6 = []; BFL7 = []; BFL8 = []; BFL9 = []; BFL10 = []; BFL11 = []; BFL12 = []; BFL13 = []
AF1=[]; AF2=[]; AF3=[]; AF4=[]; AF5=[]; AF6=[]; AF7=[]; AF8=[]; AF9=[]; AF10=[]; AF11=[]; AF12=[]; AF13=[]
Loss1 =[]; Loss2 =[]; Loss3 =[]; Loss4 =[]
Loss5 =[]; Loss6 =[]; Loss7 =[]; Loss8 =[]
Loss9 =[]; Loss10 =[]; Loss11 =[]; Loss12 =[]; Loss13 =[]
BLoss1 =[]; BLoss2 =[]; BLoss3 =[]; BLoss4 =[]
BLoss5 =[]; BLoss6 =[]; BLoss7 =[]; BLoss8 =[]
BLoss9 =[]; BLoss10 =[]; BLoss11 =[]; BLoss12 =[]; BLoss13 =[]

for i in range(AvgIndex):
    #creating VM MIPS randomly
    list_VM=[]
    for i in range(n):
        list_VM.append(random.randint(2000,20000))

    #create task MI randomly
    list_task=[]
    for j in range(m):
        list_task.append(random.randint(100000,600000))

    #Generating ETC
    ETC = []
    for i in range(n):
        temp = []
        for j in range(m):
            temp.append(int(list_task[j]/list_VM[i]))
        ETC.append(copy.deepcopy(temp))
        '''

    ##Calling HGS for 8 Transfer Functions
    print("First Transfer Function for HHO")
    TF = TF1
    md1 = HHO(objf,lb,ub,Dim, pop_size,Max_iter, ETC, TF)
    best_fit1=md1.best
    best_pos1=md1.bestIndividual
    #best_pos1, best_fit1, list_loss1 = md1.train()
    # return : the global best solution, the fitness of global best solution and the loss of training process in each epoch/iteration
    Loss1.append(list(md1.convergence))
    AF1.append(best_fit1)
    if best_fit1 < BF1:
        BF1 = best_fit1
        BP1 = best_pos1
        BLoss1 = md1.convergence
                
    print("Second Transfer Function for HHO")
    TF = TF2
    md2 = HHO(objf,lb,ub,Dim, pop_size,Max_iter, ETC, TF)
    best_fit2=md2.best
    best_pos2=md2.bestIndividual
    #best_pos2, best_fit2, list_loss2 = md2.convergence
    # return : the global best solution, the fitness of global best solution and the loss of training process in each epoch/iteration
    Loss2.append(list(md2.convergence))
    AF2.append(best_fit2)
    if best_fit2 < BF2:
        BF2 = best_fit2
        BP2 = best_pos2
        BLoss2 = md2.convergence

    print("Third Transfer Function for HHO")
    TF = TF3
    md3 = HHO(objf,lb,ub,Dim, pop_size,Max_iter, ETC, TF)
    best_fit3=md3.best
    best_pos3=md3.bestIndividual
    #best_pos3, best_fit3, list_loss3 = md3.train()
    # return : the global best solution, the fitness of global best solution and the loss of training process in each epoch/iteration
    Loss3.append(list(md3.convergence))
    AF3.append(best_fit3)
    if best_fit3 < BF3:
        BF3 = best_fit3
        BP3 = best_pos3
        BLoss3 = md3.convergence

    print("Fourth Transfer Function for HHO")
    TF = TF4
    md4 = HHO(objf,lb,ub,Dim, pop_size,Max_iter, ETC, TF)
    best_fit4=md4.best
    best_pos4=md4.bestIndividual
    #best_pos4, best_fit4, list_loss4 = md4.train()
    # return : the global best solution, the fitness of global best solution and the loss of training process in each epoch/iteration
    Loss4.append(list(md4.convergence))
    AF4.append(best_fit4)
    if best_fit4 < BF4:
        BF4 = best_fit4
        BP4 = best_pos4
        BLoss4 = md4.convergence
        '''

    print("First Transfer Function for FFA_OBL")
    TF = TF1
    md5 = FFA_CHOBL(objf,lb,ub,Dim, pop_size,Max_iter, ETC, TF)
    best_fit5=md5.best
    best_pos5=md5.bestIndividual
    #best_pos5, best_fit5, list_loss5 = md5.train()
    # return : the global best solution, the fitness of global best solution and the loss of training process in each epoch/iteration
    Loss5.append(list(md5.convergence))
    AF5.append(best_fit5)
    if best_fit5 < BF5:
        BF5 = best_fit5
        BP5 = best_pos5
        BLoss5 = md5.convergence

    print("Second Transfer Function for FFA_OBL")
    TF = TF2
    md6 = FFA_CHOBL(objf,lb,ub,Dim, pop_size,Max_iter, ETC, TF)
    best_fit6=md6.best
    best_pos6=md6.bestIndividual
    #best_pos6, best_fit6, list_loss6 = md6.train()
    # return : the global best solution, the fitness of global best solution and the loss of training process in each epoch/iteration
    Loss6.append(list(md6.convergence))
    AF6.append(best_fit6)
    if best_fit6 < BF6:
        BF6 = best_fit6
        BP6 = best_pos6
        BLoss6 = md6.convergence

    print("Third Transfer Function for FFA_OBL")
    TF = TF3
    md7 = FFA_CHOBL(objf,lb,ub,Dim, pop_size, Max_iter, ETC, TF)
    best_fit7=md7.best
    best_pos7=md7.bestIndividual
    #best_pos7, best_fit7, list_loss7 = md7.train()
    # return : the global best solution, the fitness of global best solution and the loss of training process in each epoch/iteration
    Loss7.append(list(md7.convergence))
    AF7.append(best_fit7)
    if best_fit7 < BF7:
        BF7 = best_fit7
        BP7 = best_pos7
        BLoss7 = md7.convergence

    print("Fourth Transfer Function for FFA_OBL")
    TF = TF4
    md8 = FFA_CHOBL(objf,lb,ub,Dim, pop_size,Max_iter, ETC, TF)
    best_fit8=md8.best
    best_pos8=md8.bestIndividual
    #best_pos8, best_fit8, list_loss8 = md8.train()
    # return : the global best solution, the fitness of global best solution and the loss of training process in each epoch/iteration
    Loss8.append(list(md8.convergence))
    AF8.append(best_fit8)
    if best_fit8 < BF8:
        BF8 = best_fit8
        BP8 = best_pos8
        BLoss8 = md8.convergence
        

    print("First Transfer Function for FFA")
    TF = TF1
    md9 = FFA(objf,lb,ub,Dim, pop_size,Max_iter, ETC, TF)
    best_fit9=md9.best
    best_pos9=md9.bestIndividual
    #best_pos8, best_fit8, list_loss8 = md8.train()
    # return : the global best solution, the fitness of global best solution and the loss of training process in each epoch/iteration
    Loss9.append(list(md9.convergence))
    AF9.append(best_fit9)
    if best_fit9 < BF9:
        BF9 = best_fit9
        BP9 = best_pos9
        BLoss9 = md9.convergence

    print("Second Transfer Function for FFA")
    TF = TF2
    md10 = FFA(objf,lb,ub,Dim, pop_size,Max_iter, ETC, TF)
    best_fit10=md10.best
    best_pos10=md10.bestIndividual
    #best_pos8, best_fit8, list_loss8 = md8.train()
    # return : the global best solution, the fitness of global best solution and the loss of training process in each epoch/iteration
    Loss10.append(list(md10.convergence))
    AF10.append(best_fit10)
    if best_fit10 < BF10:
        BF10 = best_fit10
        BP10 = best_pos10
        BLoss10 = md10.convergence

    print("Third Transfer Function for FFA")
    TF = TF3
    md11 = FFA(objf,lb,ub,Dim, pop_size,Max_iter, ETC, TF)
    best_fit11=md11.best
    best_pos11=md11.bestIndividual
    #best_pos8, best_fit8, list_loss8 = md8.train()
    # return : the global best solution, the fitness of global best solution and the loss of training process in each epoch/iteration
    Loss11.append(list(md11.convergence))
    AF11.append(best_fit11)
    if best_fit11 < BF11:
        BF11 = best_fit11
        BP11 = best_pos11
        BLoss11 = md11.convergence

    print("Fourth Transfer Function for FFA")
    TF = TF4
    md12 = FFA(objf,lb,ub,Dim, pop_size,Max_iter, ETC, TF)
    best_fit12=md12.best
    best_pos12=md12.bestIndividual
    #best_pos8, best_fit8, list_loss8 = md8.train()
    # return : the global best solution, the fitness of global best solution and the loss of training process in each epoch/iteration
    Loss12.append(list(md12.convergence))
    AF12.append(best_fit12)
    if best_fit12 < BF12:
        BF12 = best_fit12
        BP12 = best_pos12
        BLoss12 = md12.convergence
        '''

    print("Thirteenth Transfer Function")
    TF = TF13
    md13 = HHO(objf,lb,ub,Dim, pop_size,Max_iter, ETC, TF)
    best_fit13=md13.best
    best_pos13=md13.bestIndividual
    #best_pos8, best_fit8, list_loss8 = md8.train()
    # return : the global best solution, the fitness of global best solution and the loss of training process in each epoch/iteration
    Loss13.append(list(md12.convergence))
    AF13.append(best_fit13)
    if best_fit13 < BF13:
        BF13 = best_fit13
        BP13 = best_pos13
        BLoss13 = md13.convergence
        


Loss1 = column_sum(Loss1, AvgIndex)
MF1 = statistics.mean(Loss1)
SD1 = statistics.stdev(Loss1)

Loss2 = column_sum(Loss2, AvgIndex)
MF2 = statistics.mean(Loss2)
SD2 = statistics.stdev(Loss2)

Loss3 = column_sum(Loss3, AvgIndex)
MF3 = statistics.mean(Loss3)
SD3 = statistics.stdev(Loss3)

Loss4 = column_sum(Loss4, AvgIndex)
MF4 = statistics.mean(Loss4)
SD4 = statistics.stdev(Loss4)
'''

Loss5 = column_sum(Loss5, AvgIndex)
MF5 = statistics.mean(Loss5)
SD5 = statistics.stdev(Loss5)

Loss6 = column_sum(Loss6, AvgIndex)
MF6 = statistics.mean(Loss6)
SD6 = statistics.stdev(Loss6)

Loss7 = column_sum(Loss7, AvgIndex)
MF7 = statistics.mean(Loss7)
SD7 = statistics.stdev(Loss7)

Loss8 = column_sum(Loss8, AvgIndex)
MF8 = statistics.mean(Loss8)
SD8 = statistics.stdev(Loss8)

Loss9 = column_sum(Loss9, AvgIndex)
MF9 = statistics.mean(Loss9)
SD9 = statistics.stdev(Loss9)

Loss10 = column_sum(Loss10, AvgIndex)
MF10 = statistics.mean(Loss10)
SD10 = statistics.stdev(Loss10)

Loss11 = column_sum(Loss11, AvgIndex)
MF11 = statistics.mean(Loss11)
SD11 = statistics.stdev(Loss11)

Loss12 = column_sum(Loss12, AvgIndex)
MF12 = statistics.mean(Loss12)
SD12 = statistics.stdev(Loss12)
'''
Loss13 = column_sum(Loss13, AvgIndex)
MF13 = statistics.mean(AF13)
SD13 = statistics.stdev(AF13)

print("128-2000")
print("HHO-S1", "Mean=", MF1, "SD=", SD1)
print("HHO-S2", "Mean=", MF2, "SD=", SD2)
print("HHO-S3", "Mean=", MF3, "SD=", SD3)
print("HHO-S4", "Mean=", MF4, "SD=", SD4)
'''
print("FFA_OBL-S1", "Mean=", MF5, "SD=", SD5)
print("FFA_OBL-S2", "Mean=", MF6, "SD=", SD6)
print("FFA_OBL-S3", "Mean=", MF7, "SD=", SD7)
print("FFA_OBL-S4", "Mean=", MF8, "SD=", SD8)
print("FFA-S1", "Mean=", MF9, "SD=", SD9)
print("FFA-S2", "Mean=", MF10, "SD=", SD10)
print("FFA-S3", "Mean=", MF11, "SD=", SD11)
print("FFA-S4", "Mean=", MF12, "SD=", SD12)
#print("HHO-U", "Mean=", MF13, "SD=", SD13)



#convergence curve

y = list(range(1, Max_iter+1-10))
plt.ylabel('Makespan', fontsize=12, fontweight = 'bold')
plt.xlabel('Generations', fontsize=12, fontweight = 'bold')
'''
plt.plot(y, Loss1[10:])
plt.plot(y, Loss2[10:])
plt.plot(y, Loss3[10:])
plt.plot(y, Loss4[10:])
'''
plt.plot(y, Loss5[10:])
plt.plot(y, Loss6[10:])
plt.plot(y, Loss7[10:])
plt.plot(y, Loss8[10:])
plt.plot(y, Loss9[10:])
plt.plot(y, Loss10[10:])
plt.plot(y, Loss11[10:])
plt.plot(y, Loss12[10:])
#plt.plot(y, Loss13[10:])
plt.title( 'Covergence Curve', fontsize=12, fontweight = 'bold')
plt.legend(['FFA_OBL-S1', 'FFA_OBL-S2','FFA_OBL-S3', 'FFA_OBL-S4','FFA-S1', 'FFA-S2', 'FFA-S3', 'FFA-S4'])
plt.show()

#Best convergence curve
y = list(range(1, Max_iter+1-10))
plt.ylabel('Makespan', fontsize=12, fontweight = 'bold')
plt.xlabel('Generations', fontsize=12, fontweight = 'bold')
'''
plt.plot(y, list(BLoss1)[10:])
plt.plot(y, list(BLoss2)[10:])
plt.plot(y, list(BLoss3)[10:])
plt.plot(y, list(BLoss4)[10:])
'''
plt.plot(y, list(BLoss5)[10:])
plt.plot(y, list(BLoss6)[10:])
plt.plot(y, list(BLoss7)[10:])
plt.plot(y, list(BLoss8)[10:])
plt.plot(y, list(BLoss9)[10:])
plt.plot(y, list(BLoss10)[10:])
plt.plot(y, list(BLoss11)[10:])
plt.plot(y, list(BLoss12)[10:])
#plt.plot(y, list(BLoss13)[10:])
plt.title( 'Best Covergence Curve', fontsize=12, fontweight = 'bold')
plt.legend(['FFA_OBL-S1', 'FFA_OBL-S2','FFA_OBL-S3', 'FFA_OBL-S4','FFA-S1', 'FFA-S2', 'FFA-S3', 'FFA-S4'])
plt.show()

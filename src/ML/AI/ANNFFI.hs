{-# LANGUAGE ForeignFunctionInterface #-}
module ML.AI.ANNFFI where

import Control.Parallel.Strategies
import Data.Array.Accelerate as A
import Data.Array.Accelerate.Interpreter as I
import Data.Array.Accelerate.LLVM.PTX as PTX
import Data.Array.Accelerate.IO.Foreign.ForeignPtr
import Data.Array.Accelerate.Matrix
import Data.Array.Accelerate.Sugar.Elt
import Data.ByteString
import Data.ByteString.Lazy
import Data.Map
import Foreign
import Foreign.C.String
import Foreign.C.Types
import Foreign.Marshal.Array
import Foreign.StablePtr
import Foreign.Storable
import GHC.Conc
import GHC.Prim
import ML.AI
import ML.AI.ANN
import ML.AI.Block
import ML.AI.Layer
import ML.AI.Misc
import ML.AI.Types
import Prelude as P
import Text.Megaparsec
import Text.Megaparsec.Safetensors

getANN :: Map String (AccMat Double Outp Inp) -> Maybe (ANN Double Inp Outp)
getANN m = do
    b1 <- Data.Map.lookup "adamANN$biases$0" m
    w1 <- Data.Map.lookup "adamANN$weights$0" m
    b2 <- Data.Map.lookup "adamANN$biases$1" m
    w2 <- Data.Map.lookup "adamANN$weights$1" m
    b3 <- Data.Map.lookup "adamANN$biases$2" m
    w3 <- Data.Map.lookup "adamANN$weights$2" m
    let (AccMat b1' _ _) = b1
        b1'' = AccMat b1' Outp One
    let (AccMat b2' _ _) = b2
        b2'' = AccMat b2' Outp One
    let (AccMat b3' _ _) = b3
        b3'' = AccMat b3' Outp One
    let l1 = Layer { lweights = w1, lbiases = b1'' }
        l2 = Layer { lweights = w2, lbiases = b2'' }
        l3 = Layer { lweights = w3, lbiases = b3'' }
        l1' = ANNLayer { annL = l1, annActFunc = ReLU }
        l2' = ANNLayer { annL = l2, annActFunc = ReLU }
        l3' = ANNLayer { annL = l3, annActFunc = SoftMax }
    return (ANN [l1', l2', l3'] Inp Outp)

foreign export ccall loadANNSTDouble :: CString -> IO ( StablePtr (ANNBlInfo, Vector Int, Vector Double))
loadANNSTDouble fname = do
    fname' <- peekCString fname
    bs <- Data.ByteString.Lazy.readFile fname'
    let parsed = parse (safetensors Outp Inp ) fname' bs
    case parsed of
        (Right r ) -> do
            let ann = getANN (sttensorMats r)
            case ann of
                (Just a) -> do
                    let (bl, (AccBlock a' _)) = ann2block a
                        a'' = I.run a'
                        (aint, adouble) = a''
                    newStablePtr (bl, aint, adouble)
                Nothing -> error "Invalid config."
        (Left l) -> error ("parser error : " P.++ (errorBundlePretty l))

antiAlias :: Acc (Matrix Double) -> Acc (Matrix Double)
antiAlias m = do
    stencil fn clamp m where
        fn :: Stencil3x3 Double -> Exp Double
        fn ((k11, k21, k31), (k12, k22, k32), (k13, k23, k33)) = do
            let two = constant 2.0
            (k11 + (two * k21) + k31 + (two * k12) + ((constant 4.0) * k22) + (two * k32) + k13 + (two * k23) + k33) / (constant 16.0)


foreign export ccall inferANNLayerCDouble :: ( StablePtr (ANNBlInfo, Vector Int, Vector Double)) -> Ptr Double -> IO (Ptr CDouble)
inferANNLayerCDouble inpNet inpI = do
    inpNums <- getDoubleArray (28*28) 0 inpI
    (blinfo, vint, vdouble) <- deRefStablePtr inpNet
    let ann = block2ann blinfo (AccBlock (use (vint, vdouble)) (ANNBlock, Inp, Outp))
        inpNumsM = (use (A.fromList (Z:.28:.28) inpNums))
        (_, outp) = inferANN ann (AccMat (rep0 (constant 1) (A.flatten (A.map (\x -> x / (constant 255.0) ) (antiAlias inpNumsM)))) Inp One)
        (AccMat outp' _ _) = outp
        retL = A.toList (PTX.run outp')
    newArray (P.map CDouble retL)

getDoubleArray :: Int -> Int -> Ptr Double -> IO [Double]
getDoubleArray 0 _ _ = return []
getDoubleArray n c x = do
    h <- peekElemOff x c
    t <- getDoubleArray (n - 1) (c + 1) x
    return (h : t)

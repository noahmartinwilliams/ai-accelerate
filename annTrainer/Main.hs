module Main where

import ML.AI
import Opt
import Runner
import System.Console.GetOpt
import System.Environment
import System.IO
import System.Random
import Types

main :: IO ()
main = do
    args <- getArgs
    case getOpt Permute flags args of
        (o, n, []) -> runMain (foldl (flip id) defaultCnf o) n defaultState
        (_, _, errs) -> 
            hPutStrLn stderr ((concat errs ) ++ (usageInfo "Usage: annTrainer " flags))

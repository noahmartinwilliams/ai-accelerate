module Opt where

import System.Console.GetOpt
import System.Environment
import Types

defaultCnf :: Cnf
defaultCnf = Cnf { cnfUseLogFile = Nothing, cnfOptimToUse = AdamOptimType, cnfNumInputs = 10 } 

flags :: [OptDescr (Cnf -> Cnf)]
flags = [
    Option ['l'] ["log-file"] (ReqArg (\logFile -> \config -> config { cnfUseLogFile = Just logFile }) "log.txt") "Specify log file to write to."
    ]
